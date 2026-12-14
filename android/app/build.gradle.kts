plugins {
    id("com.android.application")
}

android {
    namespace = "com.immersivevr.openxr"
    compileSdk = 34
    buildToolsVersion = "35.0.1"

    defaultConfig {
        applicationId = "com.immersivevr.openxr"
        minSdk = 29
        targetSdk = 34
        versionCode = 3
        versionName = "0.0.3"

        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    buildTypes {
        debug {
            isMinifyEnabled = false
        }
        release {
            isMinifyEnabled = false
            // Sign release builds with debug key by default for easy sideloading;
            // override with a release keystore for store distribution.
            signingConfig = signingConfigs.getByName("debug")
        }
    }

    packaging {
        jniLibs {
            useLegacyPackaging = true
            pickFirsts += listOf("**/libopenxr_loader.so")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

dependencies {
    // Khronos official OpenXR Android loader (discovers Meta Quest, PICO OS, Android XR runtimes).
    implementation("org.khronos.openxr:openxr_loader_for_android:1.1.49")
}
