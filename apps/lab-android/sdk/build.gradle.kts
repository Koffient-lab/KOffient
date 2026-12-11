import java.util.Properties
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

// No versions here: the root build already has AGP 8.13.2 and the Kotlin Gradle plugin 2.3.0 on its
// classpath (`apply false` in ../build.gradle.kts), and Gradle rejects a second version for them.
plugins {
    id("org.jetbrains.kotlin.multiplatform")
    id("com.android.library")
}

// llama.cpp source tree (tag b12199): local.properties `llama.dir=...` or -Pllama.dir=...
val localProps = Properties().apply {
    val f = rootProject.file("local.properties")
    if (f.exists()) f.inputStream().use { load(it) }
}
val llamaDir: String = (findProperty("llama.dir") as String?)
    ?: localProps.getProperty("llama.dir")
    ?: "C:/koffient-work/llama.cpp"
val buildRoot = (findProperty("koffient.buildRoot") as String?) ?: "C:/koffient-work/lab-build"
// Resolve a Windows source junction before walking to the repository's native directory.
val coreDir = (findProperty("koffient.coreDir") as String?)?.let(rootProject::file)
    ?: rootProject.projectDir.toPath().toRealPath().resolve("../../native").normalize().toFile()
val rustTargetDir = file("$buildRoot/rust-core")
val rustLibrary = file("$rustTargetDir/aarch64-linux-android/release/libkoffient_core.a")
val buildRustCore = tasks.register<Exec>("buildRustCore") {
    description = "Build the Rust runtime as an Android ARM64 static library"
    inputs.files(fileTree(coreDir) { include("**/*.rs", "**/Cargo.toml", "Cargo.lock"); exclude("target/**", "**/target/**") })
    inputs.file(rootProject.file("scripts/build_rust.py"))
    outputs.file(rustLibrary)
    commandLine((findProperty("koffient.python") as String?) ?: "python",
        rootProject.file("scripts/build_rust.py").absolutePath,
        "--manifest", File(coreDir, "Cargo.toml").absolutePath,
        "--target-dir", rustTargetDir.absolutePath)
}
tasks.configureEach {
    if (name.startsWith("configureCMake") || name.startsWith("buildCMake")) dependsOn(buildRustCore)
}

kotlin {
    explicitApi()

    // The only target. Adding another one requires its own `actual class KoffientRuntime`.
    androidTarget {
        compilerOptions { jvmTarget.set(JvmTarget.JVM_17) }
    }

    compilerOptions {
        // expect/actual classes are Beta in Kotlin 2.3; acknowledge that instead of a warning per class.
        freeCompilerArgs.add("-Xexpect-actual-classes")
    }

    sourceSets {
        // commonMain deliberately has no dependencies: the public API needs only the Kotlin stdlib.
        androidMain.dependencies {
            implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.10.2")
        }
        androidUnitTest.dependencies {
            implementation("junit:junit:4.13.2")
            implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.10.2")
        }
    }
}

android {
    namespace = "dev.koffient.sdk"
    compileSdk = 36
    ndkVersion = "29.0.14206865"

    defaultConfig {
        minSdk = 31
        consumerProguardFiles("consumer-rules.pro")
        ndk { abiFilters += "arm64-v8a" }
        externalNativeBuild {
            cmake {
                arguments += listOf("-DLLAMA_DIR=$llamaDir", "-DANDROID_STL=c++_shared",
                    "-DKOFFIENT_CORE_LIBRARY=${rustLibrary.invariantSeparatorsPath}",
                    "-DKOFFIENT_CORE_INCLUDE_DIR=${File(coreDir, "crates/koffient-core/include").invariantSeparatorsPath}")
            }
        }
    }

    externalNativeBuild {
        cmake {
            path("../app/src/main/cpp/CMakeLists.txt")
            version = "3.31.6"
            buildStagingDirectory = file("$buildRoot/cxx")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}
