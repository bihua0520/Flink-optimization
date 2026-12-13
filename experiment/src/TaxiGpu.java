import java.io.IOException;
import java.nio.file.Path;

/** JNI bridge installed on the Flink TaskManager classpath for all GPU jobs. */
public final class TaxiGpu {
    static {
        String path = System.getProperty("taxi.gpu.library", System.getenv("TAXI_GPU_LIBRARY"));
        if (path == null || path.isBlank() || !Path.of(path).isAbsolute()) {
            throw new IllegalStateException("Set TAXI_GPU_LIBRARY or taxi.gpu.library to an absolute library path");
        }
        System.load(path);
    }

    private TaxiGpu() {}

    public static native void initialize() throws IOException;

    /** Returns four longs per row: window start in milliseconds, zone, count and fare in cents. */
    public static native long[] aggregate(byte[] csv) throws IOException;
}
