import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins { kotlin("jvm") }

java {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
}
kotlin { compilerOptions { jvmTarget.set(JvmTarget.JVM_17) } }

// 판독 엔진은 OpenCV·ONNX Runtime의 API만 쓴다. 실제 라이브러리는 앱(안드로이드용)과 PC 확인(데스크톱용)이 각각 넣는다.
// OpenCV는 앱과 같은 5.1(파이썬 판과 같은 버전)의 Java API로 컴파일한다. AAR 안의 classes.jar를 꺼내 쓴다.
val opencvAar: Configuration by configurations.creating
val opencvClasses = tasks.register<Copy>("opencvClasses") {
    from({ zipTree(opencvAar.singleFile) }) { include("classes.jar") }
    into(layout.buildDirectory.dir("opencv"))
}
dependencies {
    opencvAar("org.opencv:opencv:5.1.0@aar")
    compileOnly(files(layout.buildDirectory.file("opencv/classes.jar")).builtBy(opencvClasses))
    compileOnly("com.microsoft.onnxruntime:onnxruntime:1.32.0")
    testImplementation("org.openpnp:opencv:4.9.0-0")
    testImplementation("com.microsoft.onnxruntime:onnxruntime:1.32.0")
}

// PC에서 파이썬 판으로 만든 결과와 비교: gradlew :core:desktopCheck --args="..."
tasks.register<JavaExec>("desktopCheck") {
    classpath = sourceSets["test"].runtimeClasspath
    mainClass.set("redstar.plate.DesktopCheckKt")
    workingDir = rootProject.projectDir.parentFile
    jvmArgs("-Xmx8g", "-Dfile.encoding=UTF-8", "-Dstdout.encoding=UTF-8")
}
