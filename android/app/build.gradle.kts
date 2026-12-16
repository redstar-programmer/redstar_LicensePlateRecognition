import java.util.Properties

plugins {
    id("com.android.application")
    kotlin("android")
}

// 버전은 PC판과 같이 저장소의 version.py 한 곳에서 가져온다.
val appVersion: String = Regex("__version__\\s*=\\s*'([^']+)'")
    .find(rootProject.file("../version.py").readText())!!.groupValues[1]
val versionNumber = appVersion.split('.').map { it.toInt() }.let { (a, b, c) -> a * 10000 + b * 100 + c }

// 모델 5개를 APK assets로 넣는다(저장소의 models 폴더, git에는 없음).
val modelNames = listOf("yolov8n_plate_detect.onnx", "yolov8m_number_detect.onnx",
    "korean_PP-OCRv5_rec_mobile.onnx", "PP-OCRv6_rec_small.onnx", "plate_rec.onnx")
val copyModels = tasks.register<Copy>("copyModels") {
    // 모델 가중치의 라이선스 원문도 함께 넣는다(MIT, Apache-2.0은 재배포 시 원문 포함 필요).
    val licenseNames = listOf("LICENSE", "RapidOCR-LICENSE")
    into(layout.buildDirectory.dir("modelAssets"))
    from(rootProject.file("../models")) { include(modelNames); into("models") }
    from(rootProject.file("../models")) { include(licenseNames); into("licenses") }
    doFirst {
        val missing = (modelNames + licenseNames).filter { !rootProject.file("../models/$it").isFile }
        if (missing.isNotEmpty()) throw GradleException("models 폴더에 모델이 없습니다: $missing")
    }
}

val keystore = Properties().apply {
    val f = rootProject.file("keystore.properties")
    if (f.isFile) f.inputStream().use { load(it) }
}

android {
    namespace = "redstar.plate.app"
    compileSdk = 35

    defaultConfig {
        applicationId = "redstar.licenseplate"
        minSdk = 26
        targetSdk = 35
        versionCode = versionNumber
        versionName = appVersion
    }

    signingConfigs {
        if (keystore.isNotEmpty()) create("release") {
            storeFile = rootProject.file(keystore.getProperty("storeFile"))
            storePassword = keystore.getProperty("storePassword")
            keyAlias = keystore.getProperty("keyAlias")
            keyPassword = keystore.getProperty("keyPassword")
        }
    }

    buildTypes {
        // 디버그는 에뮬레이터(x86_64)에서도 돌도록, 배포판은 휴대폰(arm64)만 넣어 크기를 줄인다.
        debug { ndk { abiFilters += listOf("arm64-v8a", "x86_64") } }
        release {
            ndk { abiFilters += "arm64-v8a" }
            isMinifyEnabled = false
            if (keystore.isNotEmpty()) signingConfig = signingConfigs.getByName("release")
        }
    }

    sourceSets["main"].assets.srcDir(layout.buildDirectory.dir("modelAssets"))
    androidResources { noCompress += "onnx" }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    buildFeatures { buildConfig = true }
    packaging { jniLibs { useLegacyPackaging = true } }
}

tasks.named("preBuild") { dependsOn(copyModels) }

dependencies {
    implementation(project(":core"))
    implementation("org.opencv:opencv:5.1.0")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")
}
