#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

// ============================================================================
// Braille 亚像素点阵画布（2x4 点 = 1 字符）
//   color: 0 默认 · 1 青 · 2 绿 · 3 红 · 4 灰
// ============================================================================
struct braille_canvas {
    int char_w, char_h, px_w, px_h;
    std::vector<uint8_t> dots, color;

    braille_canvas(int cw, int ch)
        : char_w(cw), char_h(ch), px_w(cw * 2), px_h(ch * 4), dots(cw * ch, 0), color(cw * ch, 0) {}

    void clear() {
        std::fill(dots.begin(), dots.end(), 0);
        std::fill(color.begin(), color.end(), 0);
    }

    void set_pixel(int x, int y, uint8_t col) {
        if (x < 0 || x >= px_w || y < 0 || y >= px_h) return;
        int cx = x / 2, cy = y / 4, dx = x % 2, dy = y % 4;
        static const uint8_t bit_map[4][2] = {{0x01, 0x08}, {0x02, 0x10}, {0x04, 0x20}, {0x40, 0x80}};
        int idx = cy * char_w + cx;
        dots.at(idx) |= bit_map[dy][dx];
        if (col >= color.at(idx)) color.at(idx) = col;
    }

    void draw_line(int x0, int y0, int x1, int y1, uint8_t col) {
        int dx = std::abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
        int dy = -std::abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
        int err = dx + dy;
        while (true) {
            set_pixel(x0, y0, col);
            if (x0 == x1 && y0 == y1) break;
            int e2 = 2 * err;
            if (e2 >= dy) { err += dy; x0 += sx; }
            if (e2 <= dx) { err += dx; y0 += sy; }
        }
    }

    void draw_rect(int x0, int y0, int x1, int y1, uint8_t col) {
        draw_line(x0, y0, x1, y0, col);
        draw_line(x0, y1, x1, y1, col);
        draw_line(x0, y0, x0, y1, col);
        draw_line(x1, y0, x1, y1, col);
        for (int x = x0 + 2; x < x1; x += 4) draw_line(x, y0, x, y1, col);
    }

    void draw_circle(int cx, int cy, int r, uint8_t col, bool fill = true) {
        for (int dy = -r; dy <= r; ++dy)
            for (int dx = -r; dx <= r; ++dx) {
                int d2 = dx * dx + dy * dy;
                if (fill ? (d2 <= r * r) : (d2 <= r * r && d2 >= (r - 1) * (r - 1)))
                    set_pixel(cx + dx, cy + dy, col);
            }
    }
};

// 把画布编码成 ANSI 帧追加到 out。
// hud_for_row(cy) 返回「这一行右半边要追加的文字」，没有就返回空串。
inline void braille_append_frame(std::string& out, const braille_canvas& canvas,
                                 const std::function<std::string(int)>& hud_for_row) {
    uint8_t last_c = 255;
    for (int cy = 0; cy < canvas.char_h; ++cy) {
        for (int cx = 0; cx < canvas.char_w; ++cx) {
            int idx = cy * canvas.char_w + cx;
            uint8_t d = canvas.dots.at(idx);
            if (d == 0) {
                if (last_c != 0) { out += "\033[0m"; last_c = 0; }
                out.push_back(' ');
            } else {
                uint8_t c = canvas.color.at(idx);
                if (c != last_c) {
                    if (c == 1) out += "\033[1;36m";
                    else if (c == 2) out += "\033[1;32m";
                    else if (c == 3) out += "\033[1;31m";
                    else if (c == 4) out += "\033[90m";
                    else if (c == 5) out += "\033[1;37m";
                    last_c = c;
                }
                char32_t cp = 0x2800 + d;
                out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
        }
        out += "\033[0m │ ";
        last_c = 255;
        out += hud_for_row(cy);
        out += "\033[K\n";
    }
}

inline std::string make_bar(float val, int width = 18) {
    int filled = std::clamp(static_cast<int>(val * width + 0.5f), 0, width);
    std::string s = "[";
    for (int i = 0; i < width; ++i) s += (i < filled) ? "█" : "░";
    return s + "]";
}

// 取当前控制台窗口的字符行列数（拿不到就用 160×45）
#ifdef _WIN32
#include <windows.h>
inline void get_console_size(int& cols, int& rows) {
    cols = 160; rows = 45;
    CONSOLE_SCREEN_BUFFER_INFO csbi;
    if (GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &csbi)) {
        cols = csbi.srWindow.Right - csbi.srWindow.Left + 1;
        rows = csbi.srWindow.Bottom - csbi.srWindow.Top + 1;
    }
}
#else
inline void get_console_size(int& cols, int& rows) { cols = 160; rows = 45; }
#endif
