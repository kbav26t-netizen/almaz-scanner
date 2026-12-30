package ru.almaz.scanner

import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.max
import kotlin.math.sqrt

internal object SpanningLineSuppressor {

    private const val MIN_SPAN_FRACTION = 0.70
    private const val HOUGH_THRESHOLD = 150
    private const val HOUGH_MAX_GAP = 15.0
    private const val MASKING_THICKNESS = 3
    private const val BORDER_MARGIN = 15.0

    fun suppressSpanningLines(edges: Mat, imageSize: Size): Int {
        val width = imageSize.width
        val height = imageSize.height
        val minLength = MIN_SPAN_FRACTION * max(width, height)

        val lines = Mat()

        try {
            Imgproc.HoughLinesP(
                edges,
                lines,
                1.0,
                Math.PI / 180.0,
                HOUGH_THRESHOLD,
                minLength,
                HOUGH_MAX_GAP
            )

            if (lines.rows() == 0) return 0

            var suppressedCount = 0

            for (i in 0 until lines.rows()) {
                val data = lines.get(i, 0) ?: continue
                if (data.size < 4) continue

                val x1 = data[0]
                val y1 = data[1]
                val x2 = data[2]
                val y2 = data[3]

                val dx = x2 - x1
                val dy = y2 - y1
                val length = sqrt(dx * dx + dy * dy)

                if (length < minLength) continue
                if (!spansOppositeBorders(x1, y1, x2, y2, width, height)) continue

                Imgproc.line(
                    edges,
                    Point(x1, y1),
                    Point(x2, y2),
                    Scalar(0.0),
                    MASKING_THICKNESS
                )

                suppressedCount++
            }

            if (suppressedCount > 0) {
                val kernel = Imgproc.getStructuringElement(
                    Imgproc.MORPH_RECT,
                    Size(5.0, 5.0)
                )
                try {
                    Imgproc.morphologyEx(
                        edges,
                        edges,
                        Imgproc.MORPH_CLOSE,
                        kernel
                    )
                } finally {
                    kernel.release()
                }
            }

            return suppressedCount
        } finally {
            lines.release()
        }
    }

    private fun spansOppositeBorders(
        x1: Double,
        y1: Double,
        x2: Double,
        y2: Double,
        width: Double,
        height: Double
    ): Boolean {
        val margin = BORDER_MARGIN

        val horizontalSpan =
            (x1 <= margin && x2 >= width - margin) ||
            (x2 <= margin && x1 >= width - margin)

        val verticalSpan =
            (y1 <= margin && y2 >= height - margin) ||
            (y2 <= margin && y1 >= height - margin)

        return horizontalSpan || verticalSpan
    }
}
