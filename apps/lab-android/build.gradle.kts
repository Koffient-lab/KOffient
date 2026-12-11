plugins {
    alias(libs.plugins.android.application) apply false
    alias(libs.plugins.android.library) apply false
    alias(libs.plugins.kotlin.multiplatform) apply false
    alias(libs.plugins.kotlin.android) apply false
    alias(libs.plugins.kotlin.compose) apply false
}

// Build output stays outside the (synced) source folder; override with -Pkoffient.buildRoot=...
val buildRoot = (findProperty("koffient.buildRoot") as String?) ?: "C:/koffient-work/lab-build"
allprojects {
    layout.buildDirectory.set(file("$buildRoot/${project.name}"))
}
