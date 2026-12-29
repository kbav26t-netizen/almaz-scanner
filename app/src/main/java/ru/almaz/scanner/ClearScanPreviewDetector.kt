package ru.almaz.scanner

import android.graphics.PointF
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Adapted from ClearScan DocumentEdgeDetector.
 * Original: https://github.com/SuiYueMengHen/ClearScan
 * Copyright (c) 2026 SuiYueMengHen. MIT License.
 * See THIRD_PARTY_NOTICES.md.
 */
internal object ClearScanPreviewDetector {

    data class Result(
        val corners: List<PointF>?,
        val contourCount: Int,
        val quadrilateralCount: Int
    )

    private const val MIN_AREA_RATIO = 0.10

    fun detect(gray: Mat): Result {
        if (gray.empty() || gray.cols() < 64 || gray.rows() < 64) {
            return Result(null, 0, 0)
        }

        val width = gray.cols()
        val height = gray.rows()
        val blurred = Mat()
        val edges = Mat()
        val adaptive = Mat()
        val combined = Mat()
        val closed = Mat()
        val hierarchy = Mat()
        val kernel = Imgproc.getStructuringElement(
            Imgproc.MORPH_RECT, Size(5.0, 5.0)
        )
        val contours = mutableListOf<MatOfPoint>()

        try {
            Imgproc.GaussianBlur(
                gray, blurred, Size(5.0, 5.0), 0.0
            )

            val luminance = Core.mean(blurred).`val`[0]
                .coerceIn(1.0, 254.0)

            Imgproc.Canny(
                blurred,
                edges,
                max(20.0, luminance * 0.48),
                min(235.0, luminance * 1.45),
                3,
                true
            )

            Imgproc.adaptiveThreshold(
                blurred,
                adaptive,
                255.0,
                Imgproc.ADAPTIVE_THRESH_GAUSSIAN_C,
                Imgproc.THRESH_BINARY_INV,
                31,
                7.0
            )

            Core.bitwise_or(edges, adaptive, combined)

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
                .sortedByDescending { abs(Imgproc.contourArea(it)) }
                .take(48)
                .mapNotNull { contour ->
                    candidateFrom(contour, edges, width, height).also {
                        if (it != null) quadrilateralCount++
                    }
                }

            val best = candidates.maxByOrNull { it.score }
                ?: return Result(null, contourCount, quadrilateralCount)

            val normalized = best.points.map {
                PointF(
                    (it.x / width).toFloat().coerceIn(0f, 1f),
                    (it.y / height).toFloat().coerceIn(0f, 1f)
                )
            }

            return Result(normalized, contourCount, quadrilateralCount)

        } finally {
            contours.forEach { it.release() }
            listOf(
                blurred, edges, adaptive, combined,
                closed, hierarchy, kernel
            ).forEach { it.release() }
        }
    }

    private data class Candidate(
        val points: List<Point>,
        val score: Float
    )

    private fun candidateFrom(
        contour: MatOfPoint,
        edgeMask: Mat,
        width: Int,
        height: Int
    ): Candidate? {
        val area = abs(Imgproc.contourArea(contour))
        val imageArea = width.toDouble() * height
        val ratio = area / imageArea

        if (ratio < MIN_AREA_RATIO || ratio > 0.985) return null

        val curve = MatOfPoint2f(*contour.toArray())

        return try {
            val perimeter = Imgproc.arcLength(curve, true)

            listOf(.012, .017, .022, .030, .040)
                .mapNotNull { epsilon ->
                    val polygon = MatOfPoint2f()
                    try {
                        Imgproc.approxPolyDP(
                            curve, polygon, perimeter * epsilon, true
                        )
                        scoreQuad(
                            polygon.toArray().toList(),
                            area,
                            imageArea,
                            edgeMask,
                            width,
                            height
                        )
                    } finally {
                        polygon.release()
                    }
                }
                .maxByOrNull { it.score }

        } finally {
            curve.release()
        }
    }

    private fun scoreQuad(
        points: List<Point>,
        contourArea: Double,
        imageArea: Double,
        edgeMask: Mat,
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
        val quadArea = quadArea(ordered)
        val areaRatio = quadArea / imageArea

        if (areaRatio < MIN_AREA_RATIO || areaRatio > 0.985) {
            return null
        }

        val angleScore = rightAngleScore(ordered)
        if (angleScore < 0.30) return null

        val rectangularity =
            (contourArea / quadArea).coerceIn(0.0, 1.0)

        val centerX = ordered.sumOf { it.x } / 4.0
        val centerY = ordered.sumOf { it.y } / 4.0

        val centerDistance =
            hypot(centerX / width - 0.5, centerY / height - 0.5) / 0.707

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
            ((areaRatio - MIN_AREA_RATIO) / (0.72 - MIN_AREA_RATIO))
                .coerceIn(0.0, 1.0)

        val edgeScore = edgeSupport(edgeMask, ordered)

        val score = (
            areaScore * 0.29 +
            angleScore * 0.18 +
            rectangularity * 0.10 +
            centerScore * 0.09 +
            borderScore * 0.03 +
            edgeScore * 0.22 +
            0.09
        ).toFloat()

        return Candidate(ordered, score.coerceIn(0f, 1f))
    }

    private fun edgeSupport(
        mask: Mat,
        points: List<Point>
    ): Double {
        var hits = 0
        var total = 0

        points.indices.forEach { index ->
            val from = points[index]
            val to = points[(index + 1) % points.size]

            repeat(40) { step ->
                val t = step / 39.0

                val x = (from.x + (to.x - from.x) * t)
                    .toInt().coerceIn(1, mask.cols() - 2)

                val y = (from.y + (to.y - from.y) * t)
                    .toInt().coerceIn(1, mask.rows() - 2)

                total++
                var found = false

                for (dy in -1..1) {
                    for (dx in -1..1) {
                        if (
                            mask.get(y + dy, x + dx)
                                ?.firstOrNull()?.let { it > 0 } == true
                        ) {
                            found = true
                        }
                    }
                }

                if (found) hits++
            }
        }

        return if (total == 0) 0.0
        else hits.toDouble() / total
    }

    private fun orderCorners(points: List<Point>): List<Point> {
        val topLeft = points.minBy { it.x + it.y }
        val bottomRight = points.maxBy { it.x + it.y }
        val topRight = points.maxBy { it.x - it.y }
        val bottomLeft = points.minBy { it.x - it.y }

        return listOf(topLeft, topRight, bottomRight, bottomLeft)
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
