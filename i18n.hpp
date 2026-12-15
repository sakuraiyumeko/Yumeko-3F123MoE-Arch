#pragma once
#include <string>

// ============================================================================
// i18n —— 按 Windows 的「用户界面语言」自动选中文 / 英文
//   用法:  T("中文", "English")
// ============================================================================
namespace i18n {

enum Lang { ZH, EN };
inline Lang lang = EN;

// 实现放在 main.cpp（那儿有 windows.h，不会跟 NOMINMAX / std::min 打架）
void detect_from_system();

inline bool zh() { return lang == ZH; }

}  // namespace i18n

#define T(zh_str, en_str) (i18n::zh() ? (zh_str) : (en_str))
