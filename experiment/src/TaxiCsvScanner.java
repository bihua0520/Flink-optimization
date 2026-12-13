import java.io.IOException;
import java.io.InputStream;
import java.util.Arrays;

import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.VectorSpecies;

public final class TaxiCsvScanner {
    private static final int BUFFER_BYTES = 16 * 1024;
    private static final byte COMMA = ',';
    private static final byte LF = '\n';
    private static final byte CR = '\r';

    private final InputStream input;
    private final boolean vectorized;
    private byte[] buffer = new byte[BUFFER_BYTES];
    private int[] delimiters = new int[BUFFER_BYTES];
    private int bufferEnd;
    private int rowStart;
    private int delimiterCount;
    private int nextDelimiter;
    private boolean endOfInput;

    long epochMs;
    int zone;
    long fareCents;

    public TaxiCsvScanner(InputStream input, boolean vectorized) {
        this.input = input;
        this.vectorized = vectorized;
    }

    public boolean read() throws IOException {
        while (delimiterCount - nextDelimiter < 3 && !endOfInput) {
            refill();
        }
        if (rowStart == bufferEnd) {
            return false;
        }
        if (delimiterCount - nextDelimiter < 2) {
            throw new IOException("Expected three CSV fields");
        }

        int first = delimiters[nextDelimiter++];
        int second = delimiters[nextDelimiter++];
        int end = nextDelimiter < delimiterCount ? delimiters[nextDelimiter++] : bufferEnd;
        if (buffer[first] != COMMA || buffer[second] != COMMA || (end < bufferEnd && buffer[end] != LF)) {
            throw new IOException("Expected two commas followed by a line ending");
        }
        int fareEnd = end > second + 1 && buffer[end - 1] == CR ? end - 1 : end;
        epochMs = parseDecimal(rowStart, first);
        long parsedZone = parseDecimal(first + 1, second);
        if (parsedZone < Integer.MIN_VALUE || parsedZone > Integer.MAX_VALUE) {
            throw new IOException("Pickup zone exceeds the signed integer range");
        }
        zone = (int) parsedZone;
        fareCents = parseDecimal(second + 1, fareEnd);
        rowStart = end < bufferEnd ? end + 1 : end;
        return true;
    }

    private void refill() throws IOException {
        int remaining = bufferEnd - rowStart;
        if (remaining == buffer.length) {
            buffer = Arrays.copyOf(buffer, Math.multiplyExact(buffer.length, 2));
            delimiters = new int[buffer.length];
        } else {
            System.arraycopy(buffer, rowStart, buffer, 0, remaining);
        }
        int available = buffer.length - remaining;
        int received = input.readNBytes(buffer, remaining, available);
        endOfInput = received < available;
        rowStart = 0;
        bufferEnd = remaining + received;
        nextDelimiter = 0;
        delimiterCount = vectorized
                ? VectorDelimiters.scan(buffer, bufferEnd, delimiters)
                : scanScalar(buffer, 0, bufferEnd, delimiters, 0);
    }

    private static int scanScalar(byte[] bytes, int start, int end, int[] offsets, int count) {
        for (int index = start; index < end; index++) {
            byte value = bytes[index];
            if (value == COMMA || value == LF) {
                offsets[count++] = index;
            }
        }
        return count;
    }

    private long parseDecimal(int start, int end) throws IOException {
        if (start == end) {
            throw new IOException("Empty CSV field");
        }
        boolean negative = buffer[start] == '-';
        if (negative || buffer[start] == '+') {
            start++;
        }
        if (start == end) {
            throw new IOException("Expected digits after numeric sign");
        }

        // Accumulating negatively also supports Long.MIN_VALUE, whose positive
        // counterpart does not fit in a signed long.
        long value = 0;
        int safeEnd = start + Math.min(end - start, 18);
        for (int index = start; index < safeEnd; index++) {
            value = value * 10 - digitAt(index);
        }
        long limit = negative ? Long.MIN_VALUE : -Long.MAX_VALUE;
        for (int index = safeEnd; index < end; index++) {
            int digit = digitAt(index);
            if (value < limit / 10 || value * 10 < limit + digit) {
                throw new IOException("CSV field exceeds the signed long range");
            }
            value = value * 10 - digit;
        }
        return negative ? value : -value;
    }

    private int digitAt(int index) throws IOException {
        int digit = buffer[index] - '0';
        if (digit < 0 || digit > 9) {
            throw new IOException("Expected an ASCII decimal digit");
        }
        return digit;
    }

    // Load the incubator module only when the vector scanner is selected.
    private static final class VectorDelimiters {
        private static final VectorSpecies<Byte> LANES = ByteVector.SPECIES_256;
        private static final long BYTE_HIGH_BITS = 0x8080808080808080L;

        private static int scan(byte[] bytes, int end, int[] offsets) {
            long[] laneWords = new long[LANES.vectorByteSize() / Long.BYTES];
            int count = 0;
            int index = 0;
            int vectorEnd = LANES.loopBound(end);
            for (; index < vectorEnd; index += LANES.length()) {
                ByteVector block = ByteVector.fromArray(LANES, bytes, index);
                block.eq(COMMA).or(block.eq(LF)).toVector().reinterpretAsLongs().intoArray(laneWords, 0);
                for (int word = 0; word < laneWords.length; word++) {
                    // A true lane has all bits set. Retain one bit per byte
                    // and enumerate matches in the original byte order.
                    long mask = laneWords[word] & BYTE_HIGH_BITS;
                    while (mask != 0) {
                        int lane = Long.numberOfTrailingZeros(mask) / Byte.SIZE;
                        offsets[count++] = index + word * Long.BYTES + lane;
                        mask &= mask - 1;
                    }
                }
            }
            return scanScalar(bytes, index, end, offsets, count);
        }
    }
}
