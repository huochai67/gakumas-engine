#ifndef GAKUMAS_ENGINE_H
#define GAKUMAS_ENGINE_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Opaque owned handles. Master is immutable & thread-safe; boards retain an Arc<Master>.
 * Fork only at command boundaries. One thread at a time per board; independent forks may
 * run in parallel. All returned strings are thread-local NUL-terminated UTF-8 borrowed
 * until the next JSON-returning call on the same thread. */
typedef struct GeMaster GeMaster;
typedef struct GeBoard GeBoard;

/* Master lifecycle: accepts `.gkmp` binary pack, JSON pack, or raw master directory. */
GeMaster *ge_master_open_path(const char *path_utf8);
GeMaster *ge_master_open_bytes(const uint8_t *data, uint32_t bytes);
void ge_master_close(GeMaster *master);

/* Board lifecycle. */
GeBoard *ge_board_open(const GeMaster *master, const uint8_t *opening_json, uint32_t bytes);
GeBoard *ge_board_fork(const GeBoard *board);
void ge_board_close(GeBoard *board);

/* Hot-path zero-serialization primitives. */
int32_t ge_hand_len(const GeBoard *board);
int32_t ge_can_play(GeBoard *board, uint32_t hand_index);
int32_t ge_finished(const GeBoard *board);
int32_t ge_score(const GeBoard *board);
/* >=0: hand index; -1: manual end turn; -2-i: drink slot i. 0 = ok, -1 = error. */
int32_t ge_step(GeBoard *board, int32_t action);
int32_t ge_line(GeBoard *board, const int32_t *actions, uint32_t count);

/* Inspection, structured command & built-in multi-threaded solvers. */
const char *ge_state(const GeBoard *board);
const char *ge_command(GeBoard *board, const uint8_t *command_json, uint32_t bytes);
const char *ge_gnrpa_solve(const GeBoard *board, uint32_t budget_ms, uint32_t threads,
                           uint32_t level, uint32_t inner_iter, uint32_t seed);
const char *ge_pimc_search(const GeMaster *master, const uint8_t *request_json, uint32_t bytes);
const char *ge_last_error(void);

#ifdef __cplusplus
}
#endif
#endif
