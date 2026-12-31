package ru.almaz.scanner

import android.graphics.PointF
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import org.opencv.core.CvType
import org.opencv.core.Mat

class DocumentAnalyzer(
    private val onDocumentDetected: (
        List<PointF>?, Int, Int, Double, Int, String?
    ) -> Unit
) : ImageAnalysis.Analyzer {

    override fun analyze(image: ImageProxy) {
        var gray: Mat? = null

        var detected: List<PointF>? = null
        var contourCount = 0
        var quadrilateralCount = 0
        var elapsedMs = 0.0
        var strategyCount = 0
        var error: String? = null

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

            val grayMat = Mat(height, width, CvType.CV_8UC1)
            gray = grayMat
            grayMat.put(0, 0, bytes)

            val result = ClearScanPreviewDetector.detect(grayMat)

            detected = result.corners
            contourCount = result.contourCount
            quadrilateralCount = result.quadrilateralCount
            elapsedMs = result.elapsedMs
            strategyCount = result.strategyCount

        } catch (e: Exception) {
            error = "${e.javaClass.simpleName}: ${e.message}"
        } finally {
            gray?.release()
            image.close()
        }

        onDocumentDetected(
            detected,
            contourCount,
            quadrilateralCount,
            elapsedMs,
            strategyCount,
            error
        )
    }
}
