package ru.almaz.scanner

import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.CLAHE
import org.opencv.imgproc.Imgproc

/**
 * Preprocessing methods adapted from DocShot.
 * Original: https://github.com/Artemarius/DocShot
 * Copyright (c) 2026 Artem Shamsuarov. MIT License.
 * See THIRD_PARTY_NOTICES.md.
 *
 * Input must be a single-channel grayscale Mat.
 * Returned Mat is owned by the caller and must be released.
 */
internal object DocShotPreprocessor {

    fun clahe(gray: Mat): Mat {
        val enhanced = Mat()
        val blurred = Mat()
        val clahe = Imgproc.createCLAHE(3.0, Size(4.0, 4.0))

        try {
            clahe.apply(gray, enhanced)
            Imgproc.GaussianBlur(
                enhanced,
                blurred,
                Size(5.0, 5.0),
                0.0
            )
            return blurred
        } catch (error: Throwable) {
            blurred.release()
            throw error
        } finally {
            enhanced.release()
            clahe.collectGarbage()
        }
    }

    fun differenceOfGaussians(gray: Mat): Mat {
        val smallBlur = Mat()
        val largeBlur = Mat()
        val dog = Mat()

        try {
            Imgproc.GaussianBlur(
                gray,
                smallBlur,
                Size(3.0, 3.0),
                0.0
            )
            Imgproc.GaussianBlur(
                gray,
                largeBlur,
                Size(21.0, 21.0),
                0.0
            )

            Core.subtract(smallBlur, largeBlur, dog)
            Core.convertScaleAbs(dog, dog)

            return dog
        } catch (error: Throwable) {
            dog.release()
            throw error
        } finally {
            smallBlur.release()
            largeBlur.release()
        }
    }

    fun bilateral(gray: Mat): Mat {
        val filtered = Mat()

        try {
            Imgproc.bilateralFilter(
                gray,
                filtered,
                9,
                75.0,
                75.0
            )
            return filtered
        } catch (error: Throwable) {
            filtered.release()
            throw error
        }
    }
}
