#pragma once
// runtime-ui：外部 UI 切图（Image / NineSlice）RGBA8 缓存。
// 零新增三方依赖：stb_image 按需解码；路径缺失保留诊断，不崩溃。
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace prism::ui
{
    class UiImageStore
    {
    public:
        /// 追加相对路径搜索根（文档目录 / 资源目录）。空路径忽略。
        void AddSearchRoot(const std::string& root);
        void ClearSearchRoots();
        const std::vector<std::string>& SearchRoots() const { return search_roots_; }

        /// 从磁盘加载（PNG/JPG/TGA/…）。成功返回 slot≥0；失败返回 -1（不抛）。
        /// 已缓存的规范化路径直接复用同一 slot。
        int LoadOrGet(const char* path);

        /// 测试/内存入口：注册已解码 RGBA8（row-major）。失败返回 -1。
        int RegisterRgba(const char* key, int width, int height, const std::uint8_t* rgba);

        void Clear();

        int Count() const { return static_cast<int>(slots_.size()); }
        const std::uint8_t* Pixels(int slot) const;
        int Width(int slot) const;
        int Height(int slot) const;

    private:
        struct Slot
        {
            int width = 0;
            int height = 0;
            std::vector<std::uint8_t> rgba;
            std::string key;
        };

        std::string ResolvePath(const char* path) const;
        int FindOrAllocate(const std::string& key);

        std::vector<Slot> slots_;
        std::unordered_map<std::string, int> key_to_slot_;
        std::vector<std::string> search_roots_;
    };
}
