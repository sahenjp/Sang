// Sang v2 native runtime shim.
//
// This file holds no program logic: `sangc v2 build` lowers the whole MIR
// program to machine code in its own object file and links it against this
// fixed runtime. The entry point `sang_v2_main` is the Sang `main`.
#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SANG_CALL_STACK_BUDGET_BYTES (2 * 1024 * 1024)

#ifndef SANG_PRINT_RESULT
#define SANG_PRINT_RESULT 1
#endif

extern int64_t sang_v2_main(int64_t fuel);

typedef struct {
    int64_t len;
    int64_t data[];
} sang_buffer;

static int sang_argc;
static char **sang_argv;

static void sang_simple_error(const char *message) {
    fprintf(stderr, "sang runtime error: %s\n", message);
    exit(1);
}

void sangc_v2_rt_error(int64_t code) {
    if (code == 1) {
        sang_simple_error("division by zero");
    } else if (code == 2) {
        sang_simple_error("integer division overflow");
    } else if (code == 4) {
        sang_simple_error("unhandled effect");
    } else {
        sang_simple_error("maximum call depth exceeded");
    }
}

// Dynamic handler stack. A `handle` block allocates its frame on its own stack
// and links it here; a `perform` walks the chain to find the frame of its
// effect. Words: 0 previous frame, 1 effect id, 2 handler site, 3 result tag,
// 4 result value, 5.. captured values.
static int64_t sang_effect_head;
static int64_t sang_abort_frame;
static int64_t sang_abort_value;

static int64_t *sang_frame_word(int64_t frame, size_t word) {
    return (int64_t *)(uintptr_t)frame + word;
}

void sangc_v2_rt_effect_push(int64_t frame) {
    *sang_frame_word(frame, 0) = sang_effect_head;
    sang_effect_head = frame;
}

void sangc_v2_rt_effect_pop(int64_t frame) {
    sang_effect_head = *sang_frame_word(frame, 0);
}

int64_t sangc_v2_rt_effect_find(int64_t effect) {
    int64_t frame = sang_effect_head;
    while (frame != 0) {
        if (*sang_frame_word(frame, 1) == effect) {
            return frame;
        }
        frame = *sang_frame_word(frame, 0);
    }
    return 0;
}

int64_t sangc_v2_rt_effect_pending(void) {
    return sang_abort_frame;
}

void sangc_v2_rt_effect_abort(int64_t frame, int64_t value) {
    sang_abort_frame = frame;
    sang_abort_value = value;
}

int64_t sangc_v2_rt_effect_take(void) {
    int64_t value = sang_abort_value;
    sang_abort_frame = 0;
    sang_abort_value = 0;
    return value;
}

int64_t sangc_v2_rt_args_len(void) { return sang_argc; }

const char *sangc_v2_rt_arg_at(int64_t index) {
    if (index < 0 || index >= sang_argc)
        sang_simple_error("arg_at index out of bounds");
    return sang_argv[index];
}

int64_t sangc_v2_rt_str_count_byte(const char *s, int64_t byte) {
    int64_t count = 0;
    for (; *s; ++s) count += (unsigned char)*s == (unsigned char)byte;
    return count;
}

// The arena owns completed allocations only. File reads can still realloc
// or discard their private buffer before publishing it.
static char **strings;
static size_t string_count, string_capacity;

static char *keep_string(char *data) {
    if (string_count == string_capacity) {
        if (string_capacity > SIZE_MAX / sizeof(*strings) / 2)
            sang_simple_error("string allocation failed");
        string_capacity = string_capacity ? 2 * string_capacity : 16;
        strings = realloc(strings, string_capacity * sizeof(*strings));
        if (!strings) sang_simple_error("string allocation failed");
    }
    strings[string_count++] = data;
    return data;
}

int64_t sangc_v2_rt_str_mark(void) { return (int64_t)string_count; }

int64_t sangc_v2_rt_str_keep(int64_t mark, int64_t value, int64_t words) {
    const int64_t *roots = words ? (const int64_t *)(uintptr_t)value : &value;
    for (int64_t j = 0; j < (words ? words : 1); ++j) {
        for (size_t i = (size_t)mark; i < string_count; ++i) {
            if ((uintptr_t)strings[i] != (uintptr_t)roots[j]) continue;
            char *saved = strings[i];
            strings[i] = strings[mark];
            strings[mark++] = saved;
            break;
        }
    }
    return mark;
}

int64_t sangc_v2_rt_str_reset(int64_t mark) {
    while (string_count > (size_t)mark) free(strings[--string_count]);
    return 0;
}

static char *sang_string(size_t len) {
    if (len > INT64_MAX || len == SIZE_MAX) sang_simple_error("string too long");
    char *data = malloc(len + 1);
    if (!data) sang_simple_error("string allocation failed");
    data[len] = 0;
    return data;
}

int64_t sangc_v2_rt_str_len(const char *s) {
    return (int64_t)strlen(s);
}

int64_t sangc_v2_rt_str_byte_at(const char *s, int64_t idx) {
    if (idx < 0 || (uint64_t)idx >= strlen(s))
        sang_simple_error("str_byte_at index out of bounds");
    return (unsigned char)s[idx];
}

char *sangc_v2_rt_int_to_str(int64_t n) {
    char *data = sang_string(20); // Sign and up to 19 decimal digits.
    snprintf(data, 21, "%" PRId64, n);
    return keep_string(data);
}

int64_t sangc_v2_rt_str_eq(const char *a, const char *b) {
    return strcmp(a, b) == 0;
}

char *sangc_v2_rt_str_concat(const char *a, const char *b) {
    size_t left = strlen(a), right = strlen(b);
    if (right > SIZE_MAX - left) sang_simple_error("string too long");
    char *data = sang_string(left + right);
    memcpy(data, a, left);
    memcpy(data + left, b, right);
    return keep_string(data);
}

char *sangc_v2_rt_str_slice(const char *s, int64_t start, int64_t end) {
    if (start < 0 || end < start || (uint64_t)end > strlen(s))
        sang_simple_error("str_slice bounds out of range");
    char *data = sang_string((size_t)(end - start));
    memcpy(data, s + start, (size_t)(end - start));
    return keep_string(data);
}

// Result<T, str> uses tag 0 for Ok and 1 for Err, followed by one word.
static void sang_result_error(int64_t *out, const char *message) {
    out[0] = 1;
    out[1] = (int64_t)(uintptr_t)message;
}

void sangc_v2_rt_parse_int(const char *s, int64_t *out) {
    // Require an ASCII digit after the optional sign to reject leading space.
    const char *digits = s + (*s == '+' || *s == '-');
    if (*digits < '0' || *digits > '9') {
        sang_result_error(out, "invalid integer");
        return;
    }
    char *end;
    errno = 0;
    intmax_t value = strtoimax(s, &end, 10);
    if (*end || errno == ERANGE || value < INT64_MIN || value > INT64_MAX) {
        sang_result_error(out, "invalid integer");
        return;
    }
    out[0] = 0;
    out[1] = (int64_t)value;
}

void sangc_v2_rt_read_file(const char *path, int64_t *out) {
    FILE *file = fopen(path, "rb");
    if (!file) {
        sang_result_error(out, "read_file failed");
        return;
    }
    size_t len = 0, capacity = 4096;
    char *data = sang_string(capacity);
    for (;;) {
        size_t n = fread(data + len, 1, capacity - len, file);
        len += n;
        if (len < capacity) break;
        if (capacity > (SIZE_MAX - 1) / 2 || capacity > INT64_MAX / 2)
            sang_simple_error("string too long");
        capacity *= 2;
        data = realloc(data, capacity + 1);
        if (!data) sang_simple_error("string allocation failed");
    }
    int failed = ferror(file);
    if (fclose(file) || failed) {
        free(data);
        sang_result_error(out, "read_file failed");
        return;
    }
    if (memchr(data, 0, len)) {
        free(data);
        sang_result_error(out, "file contains NUL");
        return;
    }
    data[len] = 0;
    out[0] = 0;
    out[1] = (int64_t)(uintptr_t)keep_string(data);
}

void sangc_v2_rt_write_file(const char *path, const char *content, int64_t *out) {
    FILE *file = fopen(path, "wb");
    if (!file) {
        sang_result_error(out, "write_file failed");
        return;
    }
    size_t len = strlen(content);
    size_t written = fwrite(content, 1, len, file);
    if (fclose(file) || written != len) {
        sang_result_error(out, "write_file failed");
        return;
    }
    out[0] = 0;
    out[1] = (int64_t)len;
}

int64_t sangc_v2_rt_read_byte(void) {
    int byte = getchar();
    if (byte == EOF && ferror(stdin)) sang_simple_error("stdin read failed");
    return byte == EOF ? -1 : byte;
}

int64_t sangc_v2_rt_write_byte(int64_t value) {
    int byte = (uint8_t)value;
    if (putchar(byte) == EOF) sang_simple_error("stdout write failed");
    return byte;
}

int64_t sangc_v2_rt_buffer_alloc(int64_t len, int64_t fill) {
    if (len < 0 || (uint64_t)len > (SIZE_MAX - sizeof(sang_buffer)) / sizeof(int64_t)) {
        sang_simple_error("invalid buffer size");
    }
    size_t size = sizeof(sang_buffer) + (size_t)len * sizeof(int64_t);
    sang_buffer *buffer = (sang_buffer *)calloc(1, size);
    if (!buffer) {
        sang_simple_error("buffer allocation failed");
    }
    buffer->len = len;
    if (fill != 0) {
        for (int64_t i = 0; i < len; ++i) {
            buffer->data[i] = fill;
        }
    }
    return (int64_t)(uintptr_t)buffer;
}

static sang_buffer *sang_check_buffer(int64_t buffer) {
    if (buffer == 0) sang_simple_error("null buffer");
    return (sang_buffer *)(uintptr_t)buffer;
}

int64_t sangc_v2_rt_buffer_len(int64_t buffer) {
    return sang_check_buffer(buffer)->len;
}

static void sang_check_index(const sang_buffer *buffer, int64_t index) {
    if (index < 0 || index >= buffer->len) {
        sang_simple_error("index out of bounds");
    }
}

int64_t sangc_v2_rt_buffer_load(int64_t buffer, int64_t index) {
    sang_buffer *checked = sang_check_buffer(buffer);
    sang_check_index(checked, index);
    return checked->data[index];
}

void sangc_v2_rt_buffer_store(int64_t buffer, int64_t index, int64_t value) {
    sang_buffer *checked = sang_check_buffer(buffer);
    sang_check_index(checked, index);
    checked->data[index] = value;
}

void sangc_v2_rt_buffer_free(int64_t buffer) {
    free(sang_check_buffer(buffer));
}

static void sang_missing_integer_argument(int64_t index) {
    fprintf(stderr, "sang runtime error: missing integer argument %" PRId64 "\n", index);
    exit(1);
}

static void sang_invalid_integer_argument(int64_t index) {
    fprintf(stderr, "sang runtime error: invalid integer argument %" PRId64 "\n", index);
    exit(1);
}

static int64_t sang_parse_integer(const char *text, int64_t index) {
    const unsigned char *p = (const unsigned char *)text;
    if (*p == '+' || *p == '-') ++p;
    if (!*p) sang_invalid_integer_argument(index);
    for (const unsigned char *digit = p; *digit; ++digit) {
        if (*digit < '0' || *digit > '9') {
            sang_invalid_integer_argument(index);
        }
    }
    errno = 0;
    char *end = NULL;
    intmax_t value = strtoimax(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0' || value > INT64_MAX || value < INT64_MIN) {
        sang_invalid_integer_argument(index);
    }
    return (int64_t)value;
}

int64_t sangc_v2_rt_arg(int64_t index) {
    if (index < 0) {
        sang_simple_error("invalid argument index");
    }
    if (index >= sang_argc - 1) {
        sang_missing_integer_argument(index);
    }
    return sang_parse_integer(sang_argv[index + 1], index);
}

int main(int argc, char **argv) {
    sang_argc = argc;
    sang_argv = argv;
    int64_t result = sang_v2_main(SANG_CALL_STACK_BUDGET_BYTES);
    sangc_v2_rt_str_reset(0);
    free(strings);
#if SANG_PRINT_RESULT
    printf("%" PRId64 "\n", result);
#else
    if (fflush(stdout) == EOF) sang_simple_error("stdout write failed");
#endif
    return 0;
}
