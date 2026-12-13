import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.time.Duration;
import java.util.Arrays;
import java.util.UUID;

import org.apache.flink.api.common.RuntimeExecutionMode;
import org.apache.flink.api.common.eventtime.WatermarkStrategy;
import org.apache.flink.api.common.functions.AggregateFunction;
import org.apache.flink.api.common.functions.OpenContext;
import org.apache.flink.api.common.typeinfo.TypeInformation;
import org.apache.flink.api.java.utils.ParameterTool;
import org.apache.flink.connector.file.src.FileSource;
import org.apache.flink.connector.file.src.reader.TextLineInputFormat;
import org.apache.flink.connector.file.src.reader.SimpleStreamFormat;
import org.apache.flink.configuration.Configuration;
import org.apache.flink.core.fs.FSDataInputStream;
import org.apache.flink.streaming.api.datastream.SingleOutputStreamOperator;
import org.apache.flink.streaming.api.datastream.WindowedStream;
import org.apache.flink.streaming.api.environment.StreamExecutionEnvironment;
import org.apache.flink.streaming.api.functions.sink.RichSinkFunction;
import org.apache.flink.streaming.api.functions.windowing.ProcessWindowFunction;
import org.apache.flink.streaming.api.windowing.assigners.TumblingEventTimeWindows;
import org.apache.flink.streaming.api.windowing.windows.TimeWindow;
import org.apache.flink.util.Collector;

public final class TaxiWindowJob {
    private static final Duration WINDOW_SIZE = Duration.ofMinutes(15);
    private static final int MAX_TLC_ZONE = 265;

    public static void main(String[] args) throws Exception {
        ParameterTool parameters = ParameterTool.fromArgs(args);
        String mode = parameters.getRequired("mode");
        Path input = Path.of(parameters.getRequired("input")).normalize();
        Path output = Path.of(parameters.getRequired("output")).normalize();
        int parallelism = parameters.getInt("parallelism", 2);
        int sourceParallelism = parameters.getInt("source-parallelism", 1);
        boolean boundedReplay = parameters.getBoolean("bounded-replay", false);
        String csvScanner = parameters.get("csv-scanner", "legacy");

        if (!mode.equals("buffered") && !mode.equals("incremental") && !mode.equals("combined")) {
            throw new IllegalArgumentException("--mode must be buffered, incremental or combined");
        }
        if (mode.equals("combined") && !boundedReplay) {
            throw new IllegalArgumentException("combined mode requires --bounded-replay true");
        }
        if (!csvScanner.equals("legacy") && !csvScanner.equals("scalar") && !csvScanner.equals("avx2")
                && !csvScanner.equals("gpu") && !csvScanner.equals("native-scalar") && !csvScanner.equals("avx512")) {
            throw new IllegalArgumentException("--csv-scanner must be legacy, scalar, avx2, gpu, native-scalar or avx512");
        }
        if (!csvScanner.equals("legacy") && !mode.equals("combined")) {
            throw new IllegalArgumentException("The selected CSV scanner requires --mode combined");
        }
        if (!input.isAbsolute() || !output.isAbsolute() || input.equals(output)) {
            throw new IllegalArgumentException("--input and --output must be distinct absolute paths");
        }
        if (parallelism < 1 || sourceParallelism < 1) {
            throw new IllegalArgumentException("Parallelism must be positive");
        }

        StreamExecutionEnvironment environment = StreamExecutionEnvironment.getExecutionEnvironment();
        environment.setRuntimeMode(RuntimeExecutionMode.STREAMING);

        org.apache.flink.core.fs.Path sourcePath = new org.apache.flink.core.fs.Path(input.toUri());
        SingleOutputStreamOperator<TaxiEvent> events;
        if (mode.equals("combined")) {
            FileSource<TaxiEvent> source = FileSource.forRecordStreamFormat(
                    new WindowCombiningFormat(csvScanner), sourcePath).build();
            events = environment.fromSource(source, WatermarkStrategy.noWatermarks(), "CSV window subtotals")
                    .setParallelism(sourceParallelism);
        } else {
            FileSource<String> source = FileSource.forRecordStreamFormat(new TextLineInputFormat(), sourcePath).build();
            events = environment.fromSource(source, WatermarkStrategy.noWatermarks(), "CSV input")
                    .setParallelism(sourceParallelism)
                    .map(TaxiWindowJob::parseEvent)
                    .name("Parse taxi events")
                    .setParallelism(sourceParallelism);
        }
        // Bounded shard replay closes windows only at end of input. This avoids
        // late drops when Flink assigns shards from different time ranges to one reader.
        WatermarkStrategy<TaxiEvent> strategy = boundedReplay
                ? WatermarkStrategy.noWatermarks()
                : WatermarkStrategy.forMonotonousTimestamps();
        WatermarkStrategy<TaxiEvent> watermarks =
                strategy.withTimestampAssigner((event, previousTimestamp) -> event.epochMs);

        WindowedStream<TaxiEvent, Integer, TimeWindow> windows = events
                .assignTimestampsAndWatermarks(watermarks)
                .name("Assign event timestamps")
                .setParallelism(sourceParallelism)
                .keyBy(event -> event.zone)
                .window(TumblingEventTimeWindows.of(WINDOW_SIZE));

        SingleOutputStreamOperator<String> rows = mode.equals("buffered")
                ? windows.process(new BufferedWindow())
                : windows.aggregate(new IncrementalTotals(), new EmitTotals());

        rows.name("Window aggregation")
                .setParallelism(parallelism)
                .addSink(new CsvOutput(output.toString()))
                .name("CSV output")
                .setParallelism(1);

        environment.execute("Taxi window aggregation - " + mode);
    }

    private static TaxiEvent parseEvent(String line) {
        TaxiEvent event = new TaxiEvent();
        parseEvent(line, event);
        return event;
    }

    private static void parseEvent(String line, TaxiEvent event) {
        int firstComma = line.indexOf(',');
        int secondComma = line.indexOf(',', firstComma + 1);
        if (firstComma < 0 || secondComma < 0) {
            throw new IllegalArgumentException("Expected epoch_ms,zone,fare_cents: " + line);
        }

        event.epochMs = Long.parseLong(line, 0, firstComma, 10);
        event.zone = Integer.parseInt(line, firstComma + 1, secondComma, 10);
        event.fareCents = Long.parseLong(line, secondComma + 1, line.length(), 10);
    }

    private static String csvRow(TimeWindow window, int zone, Totals totals) {
        return window.getStart() + "," + zone + "," + totals.count + "," + totals.sumCents;
    }

    public static class TaxiEvent {
        public long epochMs;
        public int zone;
        public long fareCents;
        public long count = 1;
    }

    public static class Totals {
        public long count;
        public long sumCents;

        void add(TaxiEvent event) {
            count = Math.addExact(count, event.count);
            sumCents = Math.addExact(sumCents, event.fareCents);
        }
    }

    private static final class BufferedWindow
            extends ProcessWindowFunction<TaxiEvent, String, Integer, TimeWindow> {
        @Override
        public void process(Integer zone, Context context, Iterable<TaxiEvent> events, Collector<String> out) {
            Totals totals = new Totals();
            for (TaxiEvent event : events) {
                totals.add(event);
            }
            out.collect(csvRow(context.window(), zone, totals));
        }
    }

    private static final class IncrementalTotals implements AggregateFunction<TaxiEvent, Totals, Totals> {
        @Override
        public Totals createAccumulator() {
            return new Totals();
        }

        @Override
        public Totals add(TaxiEvent event, Totals totals) {
            totals.add(event);
            return totals;
        }

        @Override
        public Totals getResult(Totals totals) {
            return totals;
        }

        @Override
        public Totals merge(Totals first, Totals second) {
            first.count = Math.addExact(first.count, second.count);
            first.sumCents = Math.addExact(first.sumCents, second.sumCents);
            return first;
        }
    }

    private static final class EmitTotals extends ProcessWindowFunction<Totals, String, Integer, TimeWindow> {
        @Override
        public void process(Integer zone, Context context, Iterable<Totals> totals, Collector<String> out) {
            out.collect(csvRow(context.window(), zone, totals.iterator().next()));
        }
    }

    private static final class WindowCombiningFormat extends SimpleStreamFormat<TaxiEvent> {
        private final String csvScanner;

        WindowCombiningFormat(String csvScanner) {
            this.csvScanner = csvScanner;
        }

        @Override
        public Reader<TaxiEvent> createReader(Configuration config, FSDataInputStream stream) {
            return switch (csvScanner) {
                case "gpu", "native-scalar", "avx512" -> new NativeWindowCombiningReader(stream, csvScanner);
                default -> new WindowCombiningReader(stream, csvScanner);
            };
        }

        @Override
        public TypeInformation<TaxiEvent> getProducedType() {
            return TypeInformation.of(TaxiEvent.class);
        }
    }

    private static final class NativeWindowCombiningReader implements SimpleStreamFormat.Reader<TaxiEvent> {
        private final FSDataInputStream stream;
        private final String csvScanner;
        private long[] rows;
        private int next;

        NativeWindowCombiningReader(FSDataInputStream stream, String csvScanner) {
            this.stream = stream;
            this.csvScanner = csvScanner;
        }

        @Override
        public TaxiEvent read() throws IOException {
            if (rows == null) {
                // Each unsplittable CSV shard is one native call. A restored reader
                // recomputes the shard and Flink skips the already emitted rows.
                byte[] csv = stream.readAllBytes();
                rows = csvScanner.equals("gpu")
                        ? TaxiGpu.aggregate(csv)
                        : TaxiSimd.aggregate(csv, csvScanner.equals("avx512"));
                if (rows.length % 4 != 0) {
                    throw new IOException(csvScanner + " preaggregation returned an incomplete subtotal");
                }
            }
            if (next == rows.length) {
                return null;
            }
            TaxiEvent subtotal = new TaxiEvent();
            subtotal.epochMs = rows[next++];
            subtotal.zone = Math.toIntExact(rows[next++]);
            subtotal.count = rows[next++];
            subtotal.fareCents = rows[next++];
            return subtotal;
        }

        @Override
        public void close() throws IOException {
            stream.close();
        }
    }

    private static final class WindowCombiningReader implements SimpleStreamFormat.Reader<TaxiEvent> {
        private final FSDataInputStream stream;
        private final BufferedReader input;
        private final TaxiCsvScanner scanner;
        private final TaxiEvent parsed = new TaxiEvent();
        private final long[] counts = new long[MAX_TLC_ZONE + 1];
        private final long[] fares = new long[MAX_TLC_ZONE + 1];
        private boolean pending;
        private long windowStart;
        private int nextZone = counts.length;

        WindowCombiningReader(FSDataInputStream stream, String csvScanner) {
            this.stream = stream;
            boolean legacy = csvScanner.equals("legacy");
            input = legacy ? new BufferedReader(new InputStreamReader(stream, StandardCharsets.UTF_8)) : null;
            scanner = legacy ? null : new TaxiCsvScanner(stream, csvScanner.equals("avx2"));
        }

        @Override
        public TaxiEvent read() throws IOException {
            while (true) {
                while (nextZone < counts.length) {
                    int zone = nextZone++;
                    if (counts[zone] != 0) {
                        TaxiEvent subtotal = new TaxiEvent();
                        subtotal.epochMs = windowStart;
                        subtotal.zone = zone;
                        subtotal.count = counts[zone];
                        subtotal.fareCents = fares[zone];
                        return subtotal;
                    }
                }
                if (!readWindow()) {
                    return null;
                }
            }
        }

        private boolean readWindow() throws IOException {
            if (!pending && !readEvent()) {
                return false;
            }
            pending = false;
            Arrays.fill(counts, 0);
            Arrays.fill(fares, 0);
            windowStart = TimeWindow.getWindowStartWithOffset(parsed.epochMs, 0, WINDOW_SIZE.toMillis());
            accumulate();
            while (readEvent()) {
                long start = TimeWindow.getWindowStartWithOffset(parsed.epochMs, 0, WINDOW_SIZE.toMillis());
                if (start != windowStart) {
                    if (start < windowStart) {
                        throw new IOException("Window subtotals require time-ordered CSV shards");
                    }
                    pending = true;
                    break;
                }
                accumulate();
            }
            nextZone = 1;
            return true;
        }

        private boolean readEvent() throws IOException {
            if (scanner != null) {
                if (!scanner.read()) {
                    return false;
                }
                parsed.epochMs = scanner.epochMs;
                parsed.zone = scanner.zone;
                parsed.fareCents = scanner.fareCents;
                return true;
            }
            String line = input.readLine();
            if (line == null) {
                return false;
            }
            parseEvent(line, parsed);
            return true;
        }

        private void accumulate() throws IOException {
            int zone = parsed.zone;
            if (zone < 1 || zone > MAX_TLC_ZONE) {
                throw new IOException("Pickup zone is outside the prepared TLC range: " + zone);
            }
            counts[zone] = Math.incrementExact(counts[zone]);
            fares[zone] = Math.addExact(fares[zone], parsed.fareCents);
        }

        @Override
        public void close() throws IOException {
            if (input != null) {
                input.close();
            } else {
                stream.close();
            }
        }
    }

    private static final class CsvOutput extends RichSinkFunction<String> {
        private final String outputPath;
        private transient Path pendingFile;
        private transient BufferedWriter writer;

        CsvOutput(String outputPath) {
            this.outputPath = outputPath;
        }

        @Override
        public void open(OpenContext context) throws IOException {
            Path output = Path.of(outputPath);
            Path temporaryPath = output.resolveSibling("taxi-window-" + UUID.randomUUID() + ".csv.tmp");
            writer = Files.newBufferedWriter(temporaryPath, StandardCharsets.UTF_8, StandardOpenOption.CREATE_NEW,
                    StandardOpenOption.WRITE);
            pendingFile = temporaryPath;
        }

        @Override
        public void invoke(String row, Context context) throws IOException {
            writer.write(row);
            writer.newLine();
        }

        @Override
        public void finish() throws IOException {
            closeWriter();
            Files.move(pendingFile, Path.of(outputPath), StandardCopyOption.ATOMIC_MOVE,
                    StandardCopyOption.REPLACE_EXISTING);
            pendingFile = null;
        }

        @Override
        public void close() throws IOException {
            try {
                closeWriter();
            } finally {
                if (pendingFile != null) {
                    Files.deleteIfExists(pendingFile);
                }
            }
        }

        private void closeWriter() throws IOException {
            if (writer != null) {
                writer.close();
                writer = null;
            }
        }
    }
}
