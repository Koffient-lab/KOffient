package dev.koffient.lab

import java.io.File

object Device {
    /**
     * The cores to compute on: outside the slowest cpufreq policy (the little cores) and outside a single-core
     * fastest policy (a prime core). Read from the policies' related_cpus, not from availableProcessors(): the kernel
     * takes idle big cores offline (on a OnePlus 9R nproc says 6 of 8).
     *
     * The prime core is left out because the firmware isolates it at times (core_ctl max_cpus=0 on the 9R, with no
     * battery saver on): then one thread per big core puts two threads on one core, and generation falls from ~19 to
     * ~0.1 tok/s, since every ggml barrier waits for the thread that is not running. On the 9R this gives cpu4-6
     * (A77 2.42 GHz): 19.6 tok/s on an empty context, as fast as four threads with the prime core online.
     */
    fun bigCpus(): List<Int> {
        val policies = File("/sys/devices/system/cpu/cpufreq").listFiles { f -> f.name.startsWith("policy") }
            ?.mapNotNull { p ->
                val max = File(p, "cpuinfo_max_freq").readTextOrNull()?.trim()?.toLongOrNull() ?: return@mapNotNull null
                val cpus = File(p, "related_cpus").readTextOrNull()?.trim()?.split(Regex("\\s+"))
                    ?.mapNotNull { it.toIntOrNull() } ?: return@mapNotNull null
                max to cpus
            }.orEmpty()
        if (policies.size < 2) return emptyList()
        val slowest = policies.minOf { it.first }
        var big = policies.filter { it.first > slowest }
        val fastest = big.maxByOrNull { it.first }
        if (big.size > 1 && fastest != null && fastest.second.size == 1) big = big - fastest
        return big.flatMap { it.second }.sorted()
    }

    fun bigCores(): Int = bigCpus().size.takeIf { it > 0 } ?: Runtime.getRuntime().availableProcessors().coerceIn(1, 4)

    fun bigCpuMask(): Long = bigCpus().fold(0L) { m, c -> m or (1L shl c) }

    private fun File.readTextOrNull(): String? = try { readText() } catch (_: Exception) { null }
}
