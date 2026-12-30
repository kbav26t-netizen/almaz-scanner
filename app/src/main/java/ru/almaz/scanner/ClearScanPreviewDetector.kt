package ru.almaz.scanner

import android.graphics.PointF
import android.util.Log
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.MatOfDouble
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import java.util.Locale

/**
 * Document detection adapted from ClearScan and DocShot.
 * Sources:
 * https://github.com/SuiYueMengHen/ClearScan
 * https://github.com/Artemarius/DocShot
 *
 * Copyright and license information:
 * See THIRD_PARTY_NOTICES.md.
 */
internal object ClearScanPreviewDetector {

    data class Result(
        val corners: List<PointF>?,
        val contourCount: Int,
        val quadrilateralCount: Int,
        val elapsedMs: Double = 0.0,
        val strategyCount: Int = 0
    )

    private const val DIAGNOSTIC_LOG_INTERVAL = 30
    private val detectionTimes = ArrayList<Double>()
    private var diagnosticFrameCount = 0
    private var diagnosticFoundCount = 0
    private var diagnosticOverBudgetCount = 0
    private var diagnosticStrategyOverBudgetCount = 0
    private var diagnosticStrategyPassCount = 0
    private val diagnosticStrategyTotals = linkedMapOf<String, Double>()
    private val diagnosticStrategyCounts = linkedMapOf<String, Int>()
    private const val DIAGNOSTIC_TAG = "AlmaZDetector"

    private enum class Strategy {
        BASELINE,
        CLAHE,
        DOG,
        BILATERAL
    }

    private data class Candidate(
        val points: List<Point>,
        val score: Float,
        val edgeScore: Double
    ) {
        val confidence: Double
            get() = 0.6 * score + 0.4 * edgeScore
    }

    private data class PassResult(
        val candidate: Candidate?,
        val contourCount: Int,
        val quadrilateralCount: Int
    )

    private var edgePixelBuffer = ByteArray(0)

    private const val MIN_AREA_RATIO = 0.02
    private const val MAX_AREA_RATIO = 0.985

    private const val MIN_CONFIDENCE = 0.35
    private const val SHORT_CIRCUIT_CONFIDENCE = 0.65
    private const val STRATEGY_TIME_BUDGET_MS = 25.0

    private val KNOWN_ASPECT_RATIOS = doubleArrayOf(
        1.0 / 1.414,
        1.0 / 1.294,
        1.0 / 3.0,
        1.0 / 1.75,
        1.0 / 1.586,
        1.0
    )

    private const val ASPECT_SIGMA = 0.10

    @Synchronized
    fun detect(gray: Mat): Result {
        if (gray.empty() || gray.cols() < 64 || gray.rows() < 64) {
            return Result(null, 0, 0)
        }

        val width = gray.cols()
        val height = gray.rows()
        val frameStart = System.nanoTime()

        val requiredBufferSize = width * height
        if (edgePixelBuffer.size != requiredBufferSize) {
            edgePixelBuffer = ByteArray(requiredBufferSize)
        }

        val mean = MatOfDouble()
        val stddev = MatOfDouble()

        val strategies = try {
            Core.meanStdDev(gray, mean, stddev)

            val meanValue = mean.get(0, 0)[0]
            val stdValue = stddev.get(0, 0)[0]

            when {
                meanValue > 180.0 && stdValue < 35.0 ->
                    listOf(
                        Strategy.DOG,
                        Strategy.CLAHE,
                        Strategy.BASELINE,
                        Strategy.BILATERAL
                    )

                meanValue < 80.0 || stdValue < 40.0 ->
                    listOf(
                        Strategy.CLAHE,
                        Strategy.DOG,
                        Strategy.BASELINE,
                        Strategy.BILATERAL
                    )

                else ->
                    listOf(
                        Strategy.BASELINE,
                        Strategy.CLAHE,
                        Strategy.BILATERAL
                    )
            }
        } finally {
            mean.release()
            stddev.release()
        }

        val strategyStart = System.nanoTime()
        var best: PassResult? = null
        var passesCompleted = 0
        val strategyTimes = mutableListOf<Pair<String, Double>>()

        for (strategy in strategies) {
            val elapsed =
                (System.nanoTime() - strategyStart) / 1_000_000.0

            if (passesCompleted >= 2 && elapsed > STRATEGY_TIME_BUDGET_MS && best?.candidate != null) {
                break
            }

            val passStart = System.nanoTime()
            val prepared = when (strategy) {
                Strategy.BASELINE -> {
                    val result = Mat()
                    try {
                        Imgproc.GaussianBlur(
                            gray,
                            result,
                            Size(5.0, 5.0),
                            0.0
                        )
                        result
                    } catch (error: Throwable) {
                        result.release()
                        throw error
                    }
                }

                Strategy.CLAHE ->
                    DocShotPreprocessor.clahe(gray)

                Strategy.DOG ->
                    DocShotPreprocessor.differenceOfGaussians(gray)

                Strategy.BILATERAL ->
                    DocShotPreprocessor.bilateral(gray)
            }

            val pass = try {
                detectPass(
                    prepared,
                    width,
                    height,
                    strategy,
                    edgePixelBuffer
                )
            } finally {
                prepared.release()
            }

            strategyTimes.add(
                strategy.name to
                    ((System.nanoTime() - passStart) / 1_000_000.0)
            )

            if (
                best == null ||
                (pass.candidate?.confidence ?: -1.0) >
                (best?.candidate?.confidence ?: -1.0)
            ) {
                best = pass
            }

            passesCompleted++

            val confidence = best?.candidate?.confidence ?: 0.0

            if (confidence >= SHORT_CIRCUIT_CONFIDENCE) {
                break
            }
        }

        val strategyLoopElapsedMs =
            (System.nanoTime() - strategyStart) / 1_000_000.0

        val selected = best
        val candidate = selected?.candidate

        if (candidate == null || candidate.confidence < MIN_CONFIDENCE) {
            val elapsedMs =
                (System.nanoTime() - frameStart) / 1_000_000.0
            recordDiagnostics(
                elapsedMs, passesCompleted, false, strategyTimes,
                strategyLoopElapsedMs
            )
            return Result(
                null,
                selected?.contourCount ?: 0,
                selected?.quadrilateralCount ?: 0,
                elapsedMs,
                passesCompleted
            )
        }

        val normalized = candidate.points.map {
            PointF(
                (it.x / width).toFloat().coerceIn(0f, 1f),
                (it.y / height).toFloat().coerceIn(0f, 1f)
            )
        }

        val elapsedMs =
            (System.nanoTime() - frameStart) / 1_000_000.0
        recordDiagnostics(
            elapsedMs, passesCompleted, true, strategyTimes,
            strategyLoopElapsedMs
        )
        return Result(
            normalized,
            selected.contourCount,
            selected.quadrilateralCount,
            elapsedMs,
            passesCompleted
        )
    }

    private fun recordDiagnostics(
        elapsedMs: Double,
        strategyCount: Int,
        found: Boolean,
        strategyTimes: List<Pair<String, Double>>,
        strategyLoopElapsedMs: Double
    ) {
        detectionTimes.add(elapsedMs)
        diagnosticFrameCount++
        if (found) diagnosticFoundCount++
        if (elapsedMs > STRATEGY_TIME_BUDGET_MS) {
            diagnosticOverBudgetCount++
        }
        if (strategyLoopElapsedMs > STRATEGY_TIME_BUDGET_MS) {
            diagnosticStrategyOverBudgetCount++
        }
        diagnosticStrategyPassCount += strategyCount

        for ((name, time) in strategyTimes) {
            diagnosticStrategyTotals[name] =
                (diagnosticStrategyTotals[name] ?: 0.0) + time
            diagnosticStrategyCounts[name] =
                (diagnosticStrategyCounts[name] ?: 0) + 1
        }

        if (diagnosticFrameCount < DIAGNOSTIC_LOG_INTERVAL) return

        val sorted = detectionTimes.sorted()
        val average = sorted.average()
        val median = if (sorted.size % 2 == 0) {
            (sorted[sorted.size / 2 - 1] + sorted[sorted.size / 2]) / 2.0
        } else {
            sorted[sorted.size / 2]
        }
        val p95Index = (ceil(sorted.size * 0.95).toInt() - 1)
            .coerceIn(0, sorted.lastIndex)
        val p95 = sorted[p95Index]
        val maximum = sorted.last()
        val strategySummary = diagnosticStrategyTotals.map { (name, total) ->
            val count = diagnosticStrategyCounts[name] ?: 1
            "$name=${"%.1f".format(Locale.US, total / count)}ms"
        }.joinToString(", ")

        Log.i(
            DIAGNOSTIC_TAG,
            "frames=$diagnosticFrameCount, found=$diagnosticFoundCount, " +
                "avg=${"%.2f".format(Locale.US, average)}ms, " +
                "median=${"%.2f".format(Locale.US, median)}ms, " +
                "p95=${"%.2f".format(Locale.US, p95)}ms, " +
                "max=${"%.2f".format(Locale.US, maximum)}ms, " +
                "detectOver25ms=$diagnosticOverBudgetCount, " +
                "strategyOver25ms=$diagnosticStrategyOverBudgetCount, " +
                "strategyPasses=$diagnosticStrategyPassCount, " +
                "perStrategy=[$strategySummary]"
        )

        detectionTimes.clear()
        diagnosticFrameCount = 0
        diagnosticFoundCount = 0
        diagnosticOverBudgetCount = 0
        diagnosticStrategyOverBudgetCount = 0
        diagnosticStrategyPassCount = 0
        diagnosticStrategyTotals.clear()
        diagnosticStrategyCounts.clear()
    }

    private fun detectPass(
        source: Mat,
        width: Int,
        height: Int,
        strategy: Strategy,
        edgePixels: ByteArray
    ): PassResult {
        val resources = mutableListOf<Mat>()
        val contours = mutableListOf<MatOfPoint>()

        try {
            val edges = Mat().also { resources.add(it) }
            val adaptive = Mat().also { resources.add(it) }
            val combined = Mat().also { resources.add(it) }
            val closed = Mat().also { resources.add(it) }
            val hierarchy = Mat().also { resources.add(it) }

            val kernel = Imgproc.getStructuringElement(
                Imgproc.MORPH_RECT,
                Size(5.0, 5.0)
            ).also { resources.add(it) }

            val luminance = Core.mean(source).`val`[0]
                .coerceIn(1.0, 254.0)

            val thresholds = when (strategy) {
                Strategy.CLAHE -> Pair(30.0, 60.0)
                Strategy.DOG -> Pair(10.0, 30.0)
                else -> Pair(
                    max(20.0, luminance * 0.48),
                    min(235.0, luminance * 1.45)
                )
            }

            Imgproc.Canny(
                source,
                edges,
                thresholds.first,
                thresholds.second,
                3,
                true
            )

            if (strategy == Strategy.BASELINE) {
                Imgproc.adaptiveThreshold(
                    source,
                    adaptive,
                    255.0,
                    Imgproc.ADAPTIVE_THRESH_GAUSSIAN_C,
                    Imgproc.THRESH_BINARY_INV,
                    31,
                    7.0
                )
            }

            SpanningLineSuppressor.suppressSpanningLines(
                edges,
                Size(width.toDouble(), height.toDouble())
            )

            val edgeRows = edges.rows()
            val edgeCols = edges.cols()
            check(edgePixels.size == edgeRows * edgeCols) {
                "Edge buffer size mismatch: ${edgePixels.size}/${edgeRows * edgeCols}"
            }
            val copiedElements = edges.get(0, 0, edgePixels)

            check(copiedElements == edgePixels.size) {
                "Incomplete edge matrix copy: $copiedElements/${edgePixels.size}"
            }

            if (strategy == Strategy.BASELINE) {
                Core.bitwise_or(edges, adaptive, combined)
            } else {
                edges.copyTo(combined)
            }

            Imgproc.morphologyEx(
                combined,
                closed,
                Imgproc.MORPH_CLOSE,
                kernel,
                Point(-1.0, -1.0),
                2
            )

            Imgproc.findContours(
                closed,
                contours,
                hierarchy,
                Imgproc.RETR_LIST,
                Imgproc.CHAIN_APPROX_SIMPLE
            )

            val contourCount = contours.size
            var quadrilateralCount = 0

            val candidates = contours
                .sortedByDescending {
                    abs(Imgproc.contourArea(it))
                }
                .take(48)
                .mapNotNull { contour ->
                    candidateFrom(
                        contour,
                        edgePixels,
                        edgeRows,
                        edgeCols,
                        width,
                        height
                    ).also {
                        if (it != null) quadrilateralCount++
                    }
                }

            return PassResult(
                candidate = candidates.maxByOrNull {
                    it.confidence
                },
                contourCount = contourCount,
                quadrilateralCount = quadrilateralCount
            )

        } finally {
            contours.forEach { it.release() }

            resources.forEach { it.release() }
        }
    }

    private fun candidateFrom(
        contour: MatOfPoint,
        edgePixels: ByteArray,
        edgeRows: Int,
        edgeCols: Int,
        width: Int,
        height: Int
    ): Candidate? {
        val area = abs(Imgproc.contourArea(contour))
        val imageArea = width.toDouble() * height
        val ratio = area / imageArea

        if (ratio < MIN_AREA_RATIO || ratio > MAX_AREA_RATIO) {
            return null
        }

        val curve = MatOfPoint2f(*contour.toArray())

        return try {
            val perimeter = Imgproc.arcLength(curve, true)

            listOf(.012, .017, .022, .030, .040)
                .mapNotNull { epsilon ->
                    val polygon = MatOfPoint2f()

                    try {
                        Imgproc.approxPolyDP(
                            curve,
                            polygon,
                            perimeter * epsilon,
                            true
                        )

                        scoreQuad(
                            polygon.toArray().toList(),
                            area,
                            imageArea,
                            edgePixels,
                            edgeRows,
                            edgeCols,
                            width,
                            height
                        )
                    } finally {
                        polygon.release()
                    }
                }
                .maxByOrNull { it.confidence }

        } finally {
            curve.release()
        }
    }

    private fun scoreQuad(
        points: List<Point>,
        contourArea: Double,
        imageArea: Double,
        edgePixels: ByteArray,
        edgeRows: Int,
        edgeCols: Int,
        width: Int,
        height: Int
    ): Candidate? {
        if (points.size != 4) return null

        val polygon = MatOfPoint(*points.toTypedArray())

        val convex = try {
            Imgproc.isContourConvex(polygon)
        } finally {
            polygon.release()
        }

        if (!convex) return null

        val ordered = orderCorners(points)
        val area = quadArea(ordered)
        val areaRatio = area / imageArea

        if (
            areaRatio < MIN_AREA_RATIO ||
            areaRatio > MAX_AREA_RATIO
        ) {
            return null
        }

        val angleScore = rightAngleScore(ordered)
        if (angleScore < 0.30) return null

        val rectangularity =
            (contourArea / area).coerceIn(0.0, 1.0)

        val centerX = ordered.sumOf { it.x } / 4.0
        val centerY = ordered.sumOf { it.y } / 4.0
        val centerDistance =
            hypot(
                centerX / width - 0.5,
                centerY / height - 0.5
            ) / 0.707

        val centerScore =
            (1.0 - centerDistance).coerceIn(0.0, 1.0)

        val borderScore = ordered.map {
            min(
                min(it.x / width, 1.0 - it.x / width),
                min(it.y / height, 1.0 - it.y / height)
            )
        }.average().let {
            (it / 0.06).coerceIn(0.0, 1.0)
        }

        val areaScore =
            ((areaRatio - MIN_AREA_RATIO) /
                (0.72 - MIN_AREA_RATIO))
                .coerceIn(0.0, 1.0)

        val edgeScore =
            QuadValidator.edgeDensityScore(
                edgePixels,
                edgeRows,
                edgeCols,
                ordered
            )

        val aspectScore = aspectRatioScore(ordered)

        val score = (
            areaScore * 0.325 +
            angleScore * 0.20 +
            rectangularity * 0.10 +
            centerScore * 0.10 +
            borderScore * 0.025 +
            aspectScore * 0.125 +
            0.125
        ).toFloat().coerceIn(0f, 1f)

        return Candidate(
            ordered,
            score,
            edgeScore
        )
    }

    private fun aspectRatioScore(points: List<Point>): Double {
        val sides = DoubleArray(4) { index ->
            val next = points[(index + 1) % 4]
            hypot(
                points[index].x - next.x,
                points[index].y - next.y
            )
        }

        val sideA = (sides[0] + sides[2]) / 2.0
        val sideB = (sides[1] + sides[3]) / 2.0

        if (sideA <= 0.0 || sideB <= 0.0) return 0.0

        val ratio = min(sideA, sideB) / max(sideA, sideB)

        val distance = KNOWN_ASPECT_RATIOS.minOf {
            abs(ratio - it)
        }

        return exp(
            -(distance * distance) /
                (2.0 * ASPECT_SIGMA * ASPECT_SIGMA)
        )
    }

    private fun orderCorners(points: List<Point>): List<Point> {
        require(points.size == 4)

        val centerX = points.sumOf { it.x } / 4.0
        val centerY = points.sumOf { it.y } / 4.0

        val sorted = points.sortedBy {
            atan2(it.y - centerY, it.x - centerX)
        }

        val topLeftIndex = sorted.indices.minBy {
            sorted[it].x + sorted[it].y
        }

        return List(4) {
            sorted[(topLeftIndex + it) % 4]
        }
    }

    private fun rightAngleScore(points: List<Point>): Double =
        points.indices.map { index ->
            val previous = points[(index + 3) % 4]
            val current = points[index]
            val next = points[(index + 1) % 4]

            val ax = previous.x - current.x
            val ay = previous.y - current.y
            val bx = next.x - current.x
            val by = next.y - current.y

            val denominator = hypot(ax, ay) * hypot(bx, by)

            if (denominator < 1.0) {
                0.0
            } else {
                val angle = Math.toDegrees(
                    acos(
                        ((ax * bx + ay * by) / denominator)
                            .coerceIn(-1.0, 1.0)
                    )
                )

                (1.0 - abs(angle - 90.0) / 70.0)
                    .coerceIn(0.0, 1.0)
            }
        }.average()

    private fun quadArea(points: List<Point>): Double {
        var sum = 0.0

        for (index in points.indices) {
            val next = points[(index + 1) % points.size]

            sum += points[index].x * next.y -
                next.x * points[index].y
        }

        return max(1.0, abs(sum) / 2.0)
    }
}
