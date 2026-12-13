import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Random;

/** Measures the complete CSV scanner with the same input already resident in memory. */
public final class TaxiCsvScanBenchmark {
    private record Check(long rows, long checksum) {}

    public static void main(String[] args) throws IOException {
        byte[] bytes = Files.readAllBytes(Path.of(args[0]));
        long expectedRows = Long.parseLong(args[1]);
        int warmups = Integer.parseInt(args[2]);
        int repeats = Integer.parseInt(args[3]);
        if (expectedRows < 1 || warmups < 0 || repeats < 1) {
            throw new IllegalArgumentException("Expected positive row and repeat counts and nonnegative warmups");
        }

        Check expected = scan(bytes, false);
        if (expected.rows != expectedRows) {
            throw new IllegalStateException("Scalar scanner read " + expected.rows + " rows");
        }
        Random random = new Random(1213);
        System.out.println("round,warmup,scanner,elapsed_ns,input_rows,checksum");
        for (int round = 1; round <= warmups + repeats; round++) {
            boolean vectorFirst = random.nextBoolean();
            measure(bytes, expected, round, round <= warmups, vectorFirst);
            measure(bytes, expected, round, round <= warmups, !vectorFirst);
        }
    }

    private static Check scan(byte[] bytes, boolean vectorized) throws IOException {
        TaxiCsvScanner scanner = new TaxiCsvScanner(new ByteArrayInputStream(bytes), vectorized);
        long rows = 0;
        long checksum = 0;
        while (scanner.read()) {
            rows++;
            checksum = 31 * checksum + scanner.epochMs;
            checksum = 31 * checksum + scanner.zone;
            checksum = 31 * checksum + scanner.fareCents;
        }
        return new Check(rows, checksum);
    }

    private static void measure(byte[] bytes, Check expected, int round, boolean warmup, boolean vectorized)
            throws IOException {
        long start = System.nanoTime();
        Check actual = scan(bytes, vectorized);
        long elapsed = System.nanoTime() - start;
        if (!actual.equals(expected)) {
            throw new IllegalStateException("Scanners disagree on input checksum");
        }
        System.out.printf("%d,%s,%s,%d,%d,%d%n", round, warmup, vectorized ? "avx2" : "scalar",
                elapsed, actual.rows, actual.checksum);
    }
}
