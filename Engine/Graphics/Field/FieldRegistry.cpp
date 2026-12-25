#include "Graphics/Field/FieldRegistry.h"
#include <algorithm>

namespace prism::graphics::field {

static u32 CascadeIndex(const FieldDescriptor& desc) {
    return desc.GetUInt(FieldAttr::CascadeIndex, 0);
}

FieldRegistry& FieldRegistry::Get() {
    static FieldRegistry instance;
    return instance;
}

void FieldRegistry::Register(const FieldDescriptor& desc) {
    // Keep other fields at stable addresses when a world is unloaded.
    u32 slot = count_;
    for (u32 i = 0; i < count_; i++) {
        const auto& entry = entries_[i];
        if (!entry.active) {
            if (slot == count_) slot = i;
        } else if (entry.semantic == desc.semantic && CascadeIndex(entry.desc) == CascadeIndex(desc)) {
            slot = i;
            break;
        }
    }
    if (slot < MAX_FIELDS) {
        entries_[slot] = {desc.semantic, desc, true};
        if (slot == count_) ++count_;
    }
}

void FieldRegistry::Unregister(FieldSemantic semantic) {
    for (u32 i = 0; i < count_; i++) {
        if (entries_[i].active && entries_[i].semantic == semantic) {
            entries_[i].active = false;
        }
    }
}

void FieldRegistry::Update(FieldSemantic semantic, const FieldDescriptor& desc) {
    for (u32 i = 0; i < count_; i++) {
        if (entries_[i].active && entries_[i].semantic == semantic &&
            CascadeIndex(entries_[i].desc) == CascadeIndex(desc)) {
            entries_[i].desc = desc;
            return;
        }
    }
}

const FieldDescriptor* FieldRegistry::Find(FieldSemantic semantic) const {
    const FieldDescriptor* first = nullptr;
    for (u32 i = 0; i < count_; i++) {
        const auto& entry = entries_[i];
        if (entry.active && entry.semantic == semantic && (!first || CascadeIndex(entry.desc) < CascadeIndex(*first)))
            first = &entry.desc;
    }
    return first;
}

u32 FieldRegistry::FindCascaded(FieldSemantic base_semantic,
                                  FieldDescriptor* out,
                                  u32 max_count) const {
    // Sort before truncating so the returned parameters follow the texture slots.
    const FieldDescriptor* matches[MAX_FIELDS];
    u32 found = 0;
    for (u32 i = 0; i < count_; ++i)
        if (entries_[i].active && entries_[i].semantic == base_semantic)
            matches[found++] = &entries_[i].desc;
    std::sort(matches, matches + found, [](const auto* a, const auto* b) {
        return CascadeIndex(*a) < CascadeIndex(*b);
    });
    found = std::min(found, max_count);
    for (u32 i = 0; i < found; ++i) out[i] = *matches[i];
    return found;
}

void FieldRegistry::Clear() {
    for (u32 i = 0; i < count_; i++)
        entries_[i].active = false;
    count_ = 0;
}

} // namespace prism::graphics::field
