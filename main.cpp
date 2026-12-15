#include "taylor_agent.hpp"
#include "run_flappy.hpp"
#include "run_maze.hpp"
#include "run_plane.hpp"
#include "braille_canvas.hpp"
#include "i18n.hpp"

#include <iostream>
#include <cstdio>
#include <string>
#include <vector>
#include <cwchar>
#include <thread>
#include <chrono>
#include <cctype>
#include <cstdlib>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <imm.h>
#include <conio.h>
#endif

// ============================================================================
// main —— 控制台初始化 + 沙盒选择菜单（也可用 argv 直通）
// ============================================================================

static int read_key() {
#ifdef _WIN32
    return _getch();
#else
    return std::getchar();
#endif
}

namespace i18n {
void detect_from_system() {
#ifdef _WIN32
    unsigned short id = GetUserDefaultUILanguage();
    lang = ((id & 0x3FFu) == 0x04u) ? ZH : EN;   // 0x04 = LANG_CHINESE
#else
    lang = EN;
#endif
}
}

#ifdef _WIN32
// 在旧 conhost 里被启动（双击 exe 就是）→ 用 Windows Terminal 重拉自己
//   WT 里带 WT_SESSION，VS Code 终端里带 TERM_PROGRAM=vscode → 这两种情况原地跑
static void relaunch_in_windows_terminal(int argc, char** argv) {
    if (GetEnvironmentVariableW(L"WT_SESSION", nullptr, 0) > 0) return;
    {
        wchar_t tp[64] = {0};
        if (GetEnvironmentVariableW(L"TERM_PROGRAM", tp, 64) > 0 && std::wcscmp(tp, L"vscode") == 0) return;
    }

    wchar_t appdata[MAX_PATH] = {0};
    if (GetEnvironmentVariableW(L"LOCALAPPDATA", appdata, MAX_PATH) == 0) return;
    std::wstring wt = std::wstring(appdata) + L"\\Microsoft\\WindowsApps\\wt.exe";
    if (GetFileAttributesW(wt.c_str()) == INVALID_FILE_ATTRIBUTES) return;

    wchar_t exe[MAX_PATH] = {0};
    if (GetModuleFileNameW(nullptr, exe, MAX_PATH) == 0) return;
    std::wstring dir(exe);
    size_t p = dir.find_last_of(L"\\/");
    if (p != std::wstring::npos) dir.resize(p);

    // wt --maximized -d <dir> "<exe 全路径>" <args...>
    std::wstring cmd = L"\"" + wt + L"\" --maximized -d \"" + dir + L"\" \"" + exe + L"\"";
    for (int i = 1; i < argc; ++i) {
        cmd += L" \"";
        for (const char* q = argv[i]; *q; ++q) cmd.push_back(static_cast<wchar_t>(static_cast<unsigned char>(*q)));
        cmd += L"\"";
    }

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    std::vector<wchar_t> buf(cmd.begin(), cmd.end());
    buf.push_back(L'\0');
    if (CreateProcessW(nullptr, buf.data(), nullptr, nullptr, FALSE, 0, nullptr, dir.c_str(), &si, &pi)) {
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        ExitProcess(0);   // 本进程退出，交给 WT 里的新进程
    }
}
#endif

static void print_menu() {
    std::cout << "\033[2J\033[H\033[?25h";
    std::cout << T("\033[1;36m   Taylor-JEPA 沙盒选择\033[0m\n\n",
                   "\033[1;36m   Taylor-JEPA — sandbox select\033[0m\n\n");
    std::cout << T("   [1]  Flappy Bird    f1~f3 世界模型 + 在线 LoRA + 梦境 GA/RL\n",
                   "   [1]  Flappy Bird    f1~f3 world model + online LoRA + dream GA/RL\n");
    std::cout << T("   [2]  Grid Maze      f0 外部数据库 + 上下文切片 + 写回\n",
                   "   [2]  Grid Maze      f0 external database + context slicing + write-back\n");
    std::cout << T("   [3]  Plane          连续 2D 平面 · 走到目标点 (Braille)\n",
                   "   [3]  Plane          continuous 2D plane → goal (Braille)\n");
    std::cout << T("   [Q]  退出\n\n",
                   "   [Q]  Quit\n\n");
    std::cout << T("   按数字选择   (命令行也可: main.exe flappy | main.exe maze | main.exe plane)\n",
                   "   press a number   (CLI: main.exe flappy | main.exe maze | main.exe plane)\n");
    std::cout.flush();
}

int main(int argc, char** argv) {
#ifdef _WIN32
    relaunch_in_windows_terminal(argc, argv);
#endif
    std::atexit([]() { std::cout << "\033[?25h\033[0m"; });

#ifdef _WIN32
    SetConsoleOutputCP(65001);
    HANDLE hOut = GetStdHandle(STD_OUTPUT_HANDLE);
    DWORD dwMode = 0;
    GetConsoleMode(hOut, &dwMode);
    SetConsoleMode(hOut, dwMode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);

    // 禁用输入法（IME）：中文输入法会让 _kbhit() 持续返回 true → 按键循环空转卡死
    //   conhost： GetConsoleWindow() 就是真窗口
    //   Windows Terminal（ConPTY）：GetConsoleWindow() 只是隐藏伪窗口，要找真正的 WT 窗口
    if (HWND cons = GetConsoleWindow()) ImmAssociateContext(cons, nullptr);
    if (HWND wt = FindWindowW(L"CASCADIA_HOSTING_WINDOW_CLASS", nullptr)) ImmAssociateContext(wt, nullptr);

    // conhost 默认字体（新宋体 / Consolas）没有盲文点阵 U+2800..28FF，会显示成小方块。
    // 程序自己换成带点阵的字体（Cascadia Mono 随 VS 安装）；都失败就保持原样。
    {
        CONSOLE_FONT_INFOEX cfi{};
        cfi.cbSize = sizeof(cfi);
        if (GetCurrentConsoleFontEx(hOut, FALSE, &cfi)) {
            cfi.FontFamily = FF_MODERN | TMPF_TRUETYPE;
            for (const wchar_t* face : {L"Cascadia Mono", L"Cascadia Code", L"Segoe UI Symbol"}) {
                lstrcpynW(cfi.FaceName, face, LF_FACESIZE);
                if (SetCurrentConsoleFontEx(hOut, FALSE, &cfi)) break;
            }
        }
    }

    ShowWindow(GetConsoleWindow(), SW_MAXIMIZE);
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
#endif

    toml_config cfg;
    cfg.load("config.toml");

    i18n::detect_from_system();

    if (argc > 1) {
        std::string name = argv[1];
        if (name == "flappy") run_flappy(cfg);
        else if (name == "maze") run_maze(cfg);
        else if (name == "plane") run_plane(cfg);
        return 0;
    }

    while (true) {
        print_menu();
        int ch = read_key();
        if (ch == '1') run_flappy(cfg);
        else if (ch == '2') run_maze(cfg);
        else if (ch == '3') run_plane(cfg);
        else if (ch == 'q' || ch == 'Q' || ch == 27) return 0;
    }
}
