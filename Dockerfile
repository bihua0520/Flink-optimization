# syntax=docker/dockerfile:1
FROM flink:1.20.6-scala_2.12-java17

ENV JOB_MANAGER_RPC_ADDRESS=localhost \
    TASK_MANAGER_NUMBER_OF_TASK_SLOTS=4 \
    FLINK_ENV_JAVA_OPTS_TM="-XX:+UseG1GC -Xlog:gc"

RUN "$FLINK_HOME/bin/config-parser-utils.sh" \
      "$FLINK_HOME/conf" "$FLINK_HOME/bin" "$FLINK_HOME/lib" \
      -Drest.address=localhost -Drest.bind-address=0.0.0.0 \
      -Djobmanager.memory.process.size=1024m \
      -Dtaskmanager.memory.process.size=2048m

# Keep the two Flink JVMs in one container and stop them together.
COPY --chmod=755 <<'FLINK_START' /usr/local/bin/start-flink-local
#!/usr/bin/env bash
set -euo pipefail

pids=()

stop_flink() {
    kill -TERM "${pids[@]}" 2>/dev/null || true
    wait "${pids[@]}" || true
}

trap stop_flink EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

"$FLINK_HOME/bin/jobmanager.sh" start-foreground &
pids+=("$!")
"$FLINK_HOME/bin/taskmanager.sh" start-foreground &
pids+=("$!")

wait -n "${pids[@]}"
FLINK_START

CMD ["/usr/local/bin/start-flink-local"]
