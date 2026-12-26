package ru.almaz.scanner

import android.Manifest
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
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.layout.*
import androidx.compose.material.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            ScannerScreen(this)
        }
    }
}

@Composable
fun ScannerScreen(lifecycleOwner: LifecycleOwner) {
    val context = LocalContext.current
    var cameraVisible by remember { mutableStateOf(false) }
    var camera by remember { mutableStateOf<Camera?>(null) }
    var torchEnabled by remember { mutableStateOf(false) }
    var imageCapture by remember { mutableStateOf<ImageCapture?>(null) }
    var captureStatus by remember { mutableStateOf("Фотографии ещё не сделаны") }
    var photoCount by remember { mutableIntStateOf(0) }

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

            Spacer(modifier = Modifier.height(24.dp))

            if (cameraVisible) {
                CameraPreview(
                    lifecycleOwner = lifecycleOwner,
                    modifier = Modifier
                        .fillMaxWidth()
                        .weight(1f),
                    onCameraReady = { camera = it },
                    onImageCaptureReady = { imageCapture = it }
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
    onImageCaptureReady: (ImageCapture) -> Unit
) {
    val context = LocalContext.current

    AndroidView(
        modifier = modifier,
        factory = { ctx ->
            val previewView = PreviewView(ctx)
            val cameraProviderFuture = ProcessCameraProvider.getInstance(ctx)

            cameraProviderFuture.addListener({
                val cameraProvider = cameraProviderFuture.get()
                val preview = Preview.Builder().build()
                preview.setSurfaceProvider(previewView.surfaceProvider)
                val imageCapture = ImageCapture.Builder()
                    .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                    .build()

                cameraProvider.unbindAll()
                val boundCamera = cameraProvider.bindToLifecycle(
                    lifecycleOwner,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    preview,
                    imageCapture
                )
                onCameraReady(boundCamera)
                onImageCaptureReady(imageCapture)
            }, ContextCompat.getMainExecutor(ctx))

            previewView
        }
    )
}
