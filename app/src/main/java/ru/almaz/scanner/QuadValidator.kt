package ru.almaz.scanner

import org.opencv.core.Point
import kotlin.math.roundToInt

internal object QuadValidator {

    private const val SAMPLES_PER_EDGE = 20
    private const val DEFAULT_SEARCH_RADIUS = 3

    fun edgeDensityScore(
        pixels: ByteArray,
        rows: Int,
        cols: Int,
        quad: List<Point>,
        searchRadius: Int = DEFAULT_SEARCH_RADIUS
    ): Double {
        require(quad.size == 4)
        require(rows >= 0 && cols >= 0)
        require(pixels.size.toLong() >= rows.toLong() * cols.toLong())
        require(searchRadius >= 0)

        if (rows == 0 || cols == 0) return 0.0

        var supported = 0
        var total = 0

        for (edgeIndex in 0 until 4) {
            val start = quad[edgeIndex]
            val end = quad[(edgeIndex + 1) % 4]

            for (sample in 0..SAMPLES_PER_EDGE) {
                val t = sample.toDouble() / SAMPLES_PER_EDGE
                val x = (start.x + t * (end.x - start.x)).roundToInt()
                val y = (start.y + t * (end.y - start.y)).roundToInt()

                if (x + searchRadius < 0 || x - searchRadius >= cols) continue
                if (y + searchRadius < 0 || y - searchRadius >= rows) continue

                total++

                val yMin = (y - searchRadius).coerceAtLeast(0)
                val yMax = (y + searchRadius).coerceAtMost(rows - 1)
                val xMin = (x - searchRadius).coerceAtLeast(0)
                val xMax = (x + searchRadius).coerceAtMost(cols - 1)

                var found = false

                for (py in yMin..yMax) {
                    val rowOffset = py * cols

                    for (px in xMin..xMax) {
                        if ((pixels[rowOffset + px].toInt() and 0xFF) > 0) {
                            found = true
                            break
                        }
                    }

                    if (found) break
                }

                if (found) supported++
            }
        }

        return if (total == 0) 0.0 else supported.toDouble() / total
    }
}
