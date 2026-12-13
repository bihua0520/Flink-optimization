import java.io.IOException;
import java.nio.file.Path;

/** JNI bridge installed on the Flink TaskManager classpath for native CPU jobs. */
public final class TaxiSimd {
    static {
        String path = System.getProperty("taxi.simd.library", System.getenv("TAXI_SIMD_LIBRARY"));
        if (path == null || path.isBlank() || !Path.of(path).isAbsolute()) {
            throw new IllegalStateException("Set TAXI_SIMD_LIBRARY or taxi.simd.library to an absolute library path");
        }
        System.load(path);
    }

    private TaxiSimd() {}

    /** Returns four longs per row: window start in milliseconds, zone, count and fare in cents. */
    public static native long[] aggregate(byte[] csv, boolean vectorized) throws IOException;
}
