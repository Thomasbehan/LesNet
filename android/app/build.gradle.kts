plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val runtime = "1.32.0"

// The app carries the project's own version, so an APK always says which release it belongs to.
val release = Regex("""version='(\d+)\.(\d+)\.(\d+)'""").find(file("../../setup.py").readText())!!.groupValues.drop(1).map { it.toInt() }

// A phone only updates an app signed with the same key. Without these two, a release gets this computer's debug key.
val keystore: String? = System.getenv("LESNET_KEYSTORE")
val keystorePassword: String? = System.getenv("LESNET_KEYSTORE_PASSWORD")

// ./gradlew assembleRelease -Ppreview makes a trial copy that sits beside the released app and keeps its own spots.
val preview = providers.gradleProperty("preview").isPresent

android {
    namespace = "io.github.thomasbehan.lesnet"
    compileSdk = 35
    buildToolsVersion = "35.0.0"
    defaultConfig {
        applicationId = "io.github.thomasbehan.lesnet" + if (preview) ".preview" else ""
        manifestPlaceholders["name"] = if (preview) "LesNet preview" else "LesNet"
        minSdk = 26
        targetSdk = 35
        versionCode = release[0] * 10000 + release[1] * 100 + release[2]
        versionName = release.joinToString(".")
        ndk { abiFilters += "arm64-v8a" }
    }
    signingConfigs {
        if (keystore != null) create("lasting") {
            storeFile = file(keystore)
            storePassword = keystorePassword
            keyAlias = "lesnet"
            keyPassword = keystorePassword
        }
    }
    buildTypes {
        debug { ndk { abiFilters += "x86_64" } }                      // so that it also runs in an emulator on a PC
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName(if (keystore != null) "lasting" else "debug")
        }
    }
    androidResources { noCompress += listOf("onnx", "bin") }
    compileOptions { sourceCompatibility = JavaVersion.VERSION_17; targetCompatibility = JavaVersion.VERSION_17 }
    kotlinOptions { jvmTarget = "17" }
    testOptions { unitTests.all { it.maxHeapSize = "1g" } }
}

dependencies {
    implementation("androidx.activity:activity-ktx:1.10.1")
    implementation("androidx.core:core-ktx:1.16.0")
    implementation("androidx.webkit:webkit:1.13.0")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:$runtime")
    testImplementation("com.microsoft.onnxruntime:onnxruntime:$runtime")
    testImplementation("org.json:json:20240303")
    testImplementation("junit:junit:4.13.2")
}

val assembled = file("src/main/assets/model/model.onnx")
tasks.named("preBuild") {
    doFirst {
        if (!assembled.exists()) throw GradleException("Run this first, from the top folder: python -m commands.build_phone_app")
    }
}
