# Native code binds these by name: Java_dev_koffient_sdk_NativeBridge_<method>.
-keep class dev.koffient.sdk.NativeBridge { native <methods>; }

# Native code looks up onProgress(II)V and onDelta([B)V on the listener object it is given.
-keep interface dev.koffient.sdk.EngineListener { *; }
-keepclassmembers class * implements dev.koffient.sdk.EngineListener {
    public void onProgress(int, int);
    public void onDelta(byte[]);
}
