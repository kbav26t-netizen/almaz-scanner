package ru.almaz.scanner

import android.graphics.PointF
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.imgproc.Imgproc
import kotlin.math.atan2

class DocumentAnalyzer(
    private val onDocumentDetected: (List<PointF>?) -> Unit
) : ImageAnalysis.Analyzer {

    override fun analyze(image: ImageProxy) {
        var gray: Mat? = null
        var blurred: Mat? = null
        var edges: Mat? = null
        var hierarchy: Mat? = null
        val contours = ArrayList<MatOfPoint>()

        try {
            val plane = image.planes[0]
            val buffer = plane.buffer
            val basePosition = buffer.position()
            val width = image.width
            val height = image.height
            val bytes = ByteArray(width * height)

            for (row in 0 until height) {
                for (col in 0 until width) {
                    bytes[row * width + col] = buffer.get(
                        basePosition + row * plane.rowStride +
                            col * plane.pixelStride
                    )
                }
            }

            gray = Mat(height, width, CvType.CV_8UC1)
            gray.put(0, 0, bytes)

            blurred = Mat()
            Imgproc.GaussianBlur(
                gray,
                blurred,
                org.opencv.core.Size(5.0, 5.0),
                0.0
            )

            edges = Mat()
            Imgproc.Canny(blurred, edges, 50.0, 150.0)

            hierarchy = Mat()
            Imgproc.findContours(
                edges,
                contours,
                hierarchy,
                Imgproc.RETR_LIST,
                Imgproc.CHAIN_APPROX_SIMPLE
            )

            val imageArea = width.toDouble() * height
            var detected: List<PointF>? = null

            for (contour in contours.sortedByDescending {
                Imgproc.contourArea(it)
            }.take(10)) {
                val curve = MatOfPoint2f(*contour.toArray())
                val approx = MatOfPoint2f()

                try {
                    val perimeter = Imgproc.arcLength(curve, true)
                    Imgproc.approxPolyDP(
                        curve,
                        approx,
                        perimeter * 0.02,
                        true
                    )

                    if (approx.total() == 4L &&
                        Imgproc.contourArea(contour) > imageArea * 0.15
                    ) {
                        val points = approx.toArray()
                        val centerX = points.map { it.x }.average()
                        val centerY = points.map { it.y }.average()

                        val ordered = points.sortedBy {
                            atan2(it.y - centerY, it.x - centerX)
                        }

                        detected = ordered.map {
                            PointF(
                                (it.x / width).toFloat(),
                                (it.y / height).toFloat()
                            )
                        }
                        break
                    }
                } finally {
                    approx.release()
                    curve.release()
                }
            }

            onDocumentDetected(detected)

        } catch (_: Exception) {
            onDocumentDetected(null)
        } finally {
            contours.forEach { it.release() }
            hierarchy?.release()
            edges?.release()
            blurred?.release()
            gray?.release()
            image.close()
        }
    }
}
