plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val accordAppId: String =
    (project.findProperty("accordAppId") as String?)
        ?.trim()
        ?.takeIf { it.isNotEmpty() }
        ?: "com.pokanymous.accord"

val accordEngineName: String =
    (project.findProperty("accordEngineName") as String?)
        ?.trim()
        ?.takeIf { it.isNotEmpty() }
        ?: "accord-engine-worker"

val forbiddenPluginSuffixes = listOf(".so", ".dll", ".dylib", ".pdb", ".d")
require(
    Regex("^accord-engine-[A-Za-z0-9._-]+$").matches(accordEngineName) &&
        forbiddenPluginSuffixes.none { accordEngineName.lowercase().endsWith(it) }
) {
    "Invalid accordEngineName '$accordEngineName': must match ^accord-engine-[A-Za-z0-9._-]+$ and not end with ${forbiddenPluginSuffixes.joinToString(", ")}"
}

android {
    namespace = "com.pokanymous.accord"
    compileSdk = 36

    defaultConfig {
        applicationId = accordAppId
        minSdk = 28
        targetSdk = 36
        versionCode = 1
        versionName = "0.6.0"

        ndk {
            abiFilters += listOf("arm64-v8a")
        }

        buildConfigField(
            "String",
            "ACCORD_ENGINE_PLUGIN_NAME",
            "\"$accordEngineName\""
        )
    }

    buildTypes {
        debug {
            isMinifyEnabled = false
        }
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_1_8
        targetCompatibility = JavaVersion.VERSION_1_8
    }

    kotlinOptions {
        jvmTarget = "1.8"
    }

    buildFeatures {
        buildConfig = true
    }

    packaging {
        jniLibs {
            // Ensure libaccord.so and libaccord_engine.so are extracted into nativeLibraryDir
            // so ProcessBuilder can execute them directly on arm64-v8a devices.
            useLegacyPackaging = true
            // Preserve 32-bit Hexagon DSP (EM_QDSP6) skeleton libraries without running ARM64 llvm-strip.
            keepDebugSymbols += "**/libggml-htp-*.so"
        }
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    testImplementation("junit:junit:4.13.2")
}
