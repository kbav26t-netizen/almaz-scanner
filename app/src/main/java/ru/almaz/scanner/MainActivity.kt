package ru.almaz.scanner

import android.Manifest
import android.graphics.PointF
import android.content.pm.PackageManager
import android.content.ContentValues
import android.provider.MediaStore
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.Camera
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import android.util.Size
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.Canvas
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.material.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import org.opencv.android.OpenCVLoader
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val openCvReady = OpenCVLoader.initLocal()
        setContent {
            ScannerScreen(this, openCvReady)
        }
    }
}

@Composable
fun ScannerScreen(lifecycleOwner: LifecycleOwner, openCvReady: Boolean) {
    val context = LocalContext.current
    var cameraVisible by remember { mutableStateOf(false) }
    var camera by remember { mutableStateOf<Camera?>(null) }
    var torchEnabled by remember { mutableStateOf(false) }
    var imageCapture by remember { mutableStateOf<ImageCapture?>(null) }
    var captureStatus by remember { mutableStateOf("Фотографии ещё не сделаны") }
    var photoCount by remember { mutableIntStateOf(0) }
    var documentCorners by remember { mutableStateOf<List<PointF>?>(null) }
    var analysisFrameCount by remember { mutableIntStateOf(0) }
    var contourCount by remember { mutableIntStateOf(0) }
    var quadrilateralCount by remember { mutableIntStateOf(0) }
    var analysisElapsedMs by remember { mutableStateOf(0.0) }
    var strategyCount by remember { mutableIntStateOf(0) }
    var analysisError by remember { mutableStateOf<String?>(null) }

    val permissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        cameraVisible = granted
    }

    MaterialTheme {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(16.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Center
        ) {
            Text("АлмаЗ-СканеР", style = MaterialTheme.typography.h5)
            Text(if (openCvReady) "OpenCV: OK" else "OpenCV: ERROR")
            Text("Кадров обработано: $analysisFrameCount")
            Text("Найдено контуров: $contourCount")
            Text("Четырёхугольников: $quadrilateralCount")
            Text("Время анализа: ${"%.1f".format(java.util.Locale.US, analysisElapsedMs)} мс")
            Text("Стратегий: $strategyCount")
            Text("Документ: ${if (documentCorners != null) "найден" else "не найден"}")
            if (analysisError != null) {
                Text("Ошибка: $analysisError")
            }

            Spacer(modifier = Modifier.height(24.dp))

            if (cameraVisible) {
                CameraPreview(
                    lifecycleOwner = lifecycleOwner,
                    modifier = Modifier
                        .fillMaxWidth()
                        .weight(1f),
                    onCameraReady = { camera = it },
                    onImageCaptureReady = { imageCapture = it },
                    onDocumentDetected = { points, contours, quads, elapsed, strategies, error ->
                        analysisFrameCount++
                        documentCorners = points
                        contourCount = contours
                        quadrilateralCount = quads
                        analysisElapsedMs = elapsed
                        strategyCount = strategies
                        analysisError = error
                    },
                    documentCorners = documentCorners,
                    openCvReady = openCvReady
                )
                Button(
                    enabled = imageCapture != null,
                    onClick = {
                        val name = "AlmaZ_${System.currentTimeMillis()}"
                        val contentValues = ContentValues().apply {
                            put(MediaStore.MediaColumns.DISPLAY_NAME, "$name.jpg")
                            put(MediaStore.MediaColumns.MIME_TYPE, "image/jpeg")
                            put(MediaStore.MediaColumns.RELATIVE_PATH, "Pictures/AlmaZ-Scanner")
                        }
                        val outputOptions = ImageCapture.OutputFileOptions.Builder(
                            context.contentResolver,
                            MediaStore.Images.Media.EXTERNAL_CONTENT_URI,
                            contentValues
                        ).build()

                        imageCapture?.takePicture(
                            outputOptions,
                            ContextCompat.getMainExecutor(context),
                            object : ImageCapture.OnImageSavedCallback {
                                override fun onImageSaved(
                                    outputFileResults: ImageCapture.OutputFileResults
                                ) {
                                    photoCount++
                                    captureStatus = "Сохранено фотографий: $photoCount"
                                }

                                override fun onError(exception: ImageCaptureException) {
                                    captureStatus = "Ошибка съёмки: ${exception.message}"
                                }
                            }
                        )
                    }
                ) {
                    Text("Сфотографировать документ")
                }
                Text(captureStatus)
                Button(
                    enabled = camera?.cameraInfo?.hasFlashUnit() == true,
                    onClick = {
                        val nextState = !torchEnabled
                        camera?.cameraControl?.enableTorch(nextState)
                        torchEnabled = nextState
                    }
                ) {
                    Text(if (torchEnabled) "Выключить фонарик" else "Включить фонарик")
                }
                Button(
                    onClick = {
                        camera?.cameraControl?.enableTorch(false)
                        torchEnabled = false
                        camera = null
                        imageCapture = null
                        documentCorners = null
                        cameraVisible = false
                    },
                    modifier = Modifier.padding(top = 16.dp)
                ) {
                    Text("Назад")
                }
            } else {
                Button(
                    onClick = {
                        if (ContextCompat.checkSelfPermission(
                                context,
                                Manifest.permission.CAMERA
                            ) == PackageManager.PERMISSION_GRANTED
                        ) {
                            cameraVisible = true
                        } else {
                            permissionLauncher.launch(Manifest.permission.CAMERA)
                        }
                    }
                ) {
                    Text("Сканировать документ")
                }
            }
        }
    }
}

@Composable
fun CameraPreview(
    lifecycleOwner: LifecycleOwner,
    modifier: Modifier = Modifier,
    onCameraReady: (Camera) -> Unit,
    onImageCaptureReady: (ImageCapture) -> Unit,
    onDocumentDetected: (List<PointF>?, Int, Int, Double, Int, String?) -> Unit,
    documentCorners: List<PointF>?,
    openCvReady: Boolean
) {
    val context = LocalContext.current
    val analysisExecutor = remember { Executors.newSingleThreadExecutor() }
    val screenClosed = remember { AtomicBoolean(false) }
    val cameraProviderRef = remember { AtomicReference<ProcessCameraProvider?>(null) }
    val imageAnalysisRef = remember { AtomicReference<ImageAnalysis?>(null) }
    DisposableEffect(analysisExecutor) {
        onDispose {
            screenClosed.set(true)
            imageAnalysisRef.get()?.clearAnalyzer()
            cameraProviderRef.get()?.unbindAll()
            analysisExecutor.shutdown()
        }
    }

    Box(modifier = modifier) {
    AndroidView(
        modifier = Modifier.fillMaxSize(),
        factory = { ctx ->
            val previewView = PreviewView(ctx)
            val cameraProviderFuture = ProcessCameraProvider.getInstance(ctx)

            cameraProviderFuture.addListener({
                if (screenClosed.get()) return@addListener
                val cameraProvider = cameraProviderFuture.get()
                cameraProviderRef.set(cameraProvider)
                val preview = Preview.Builder().build()
                preview.setSurfaceProvider(previewView.surfaceProvider)
                val imageCapture = ImageCapture.Builder()
                    .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                    .build()

                val resolutionSelector = ResolutionSelector.Builder()
                    .setResolutionStrategy(
                        ResolutionStrategy(
                            Size(1280, 720),
                            ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER
                        )
                    )
                    .build()

                val imageAnalysis = ImageAnalysis.Builder()
                    .setResolutionSelector(resolutionSelector)
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .build()
                imageAnalysisRef.set(imageAnalysis)
                  val useCases = mutableListOf<androidx.camera.core.UseCase>(preview, imageCapture)
                  if (openCvReady) {
                      imageAnalysis.setAnalyzer(analysisExecutor, DocumentAnalyzer { points, contours, quads, elapsed, strategies, error ->
                          ContextCompat.getMainExecutor(ctx).execute {
                              if (!screenClosed.get()) {
                                  onDocumentDetected(points, contours, quads, elapsed, strategies, error)
                              }
                          }
                      })
                      useCases.add(imageAnalysis)
                  }
                  cameraProvider.unbindAll()
                  val boundCamera = cameraProvider.bindToLifecycle(
                      lifecycleOwner,
                      CameraSelector.DEFAULT_BACK_CAMERA,
                      *useCases.toTypedArray()
                  )
                if (screenClosed.get()) {
                    cameraProvider.unbindAll()
                    return@addListener
                }
                onCameraReady(boundCamera)
                onImageCaptureReady(imageCapture)
            }, ContextCompat.getMainExecutor(ctx))

            previewView
        }
    )
        DocumentOverlay(documentCorners)
    }
}

@Composable
fun DocumentOverlay(corners: List<PointF>?) {
    if (corners == null || corners.size != 4) return

    Canvas(modifier = Modifier.fillMaxSize()) {
        val path = Path().apply {
            moveTo(
                corners[0].x * size.width,
                corners[0].y * size.height
            )
            for (i in 1 until corners.size) {
                lineTo(
                    corners[i].x * size.width,
                    corners[i].y * size.height
                )
            }
            close()
        }

        drawPath(
            path = path,
            color = Color.Green,
            style = Stroke(width = 5.dp.toPx(), cap = StrokeCap.Round)
        )
    }
}
