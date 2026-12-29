using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace PrimalEditor_Avalonia.Content;

/// <summary>
/// Per-submesh metadata extracted from a cooked .mesh binary by
/// ContentTools and persisted next to the source .fbx so the editor
/// can render the model -> submesh hierarchy without re-cooking.
/// </summary>
public sealed class ModelSubmeshEntry
{
    public string Name { get; set; } = string.Empty;
    public uint LodId { get; set; }
    public uint LodIndex { get; set; }
    public uint MeshIndex { get; set; }
    public uint MaterialIndex { get; set; }
    public uint VertexCount { get; set; }
    public uint IndexCount { get; set; }

    // ContentTools writes snake_case. Accept its keys when loading a native
    // sidecar while continuing to save the editor's existing camelCase format.
    [JsonInclude, JsonPropertyName("lod_id")] internal uint CookedLodId { set => LodId = value; }
    [JsonInclude, JsonPropertyName("lod_index")] internal uint CookedLodIndex { set => LodIndex = value; }
    [JsonInclude, JsonPropertyName("mesh_index")] internal uint CookedMeshIndex { set => MeshIndex = value; }
    [JsonInclude, JsonPropertyName("material_index")] internal uint CookedMaterialIndex { set => MaterialIndex = value; }
    [JsonInclude, JsonPropertyName("vertex_count")] internal uint CookedVertexCount { set => VertexCount = value; }
    [JsonInclude, JsonPropertyName("index_count")] internal uint CookedIndexCount { set => IndexCount = value; }
}

/// <summary>
/// Material record extracted from the cooked .mesh's material header.
/// Texture fields are references as recorded at import time (bare
/// filenames or source-relative paths), not project paths. Orm maps the
/// glTF metallicRoughnessTexture (G=roughness, B=metallic) into the
/// engine's ORM slot; empty for legacy / orm-less materials.
/// </summary>
public sealed class ModelMaterialEntry
{
    public string Name { get; set; } = string.Empty;
    public string Diffuse { get; set; } = string.Empty;
    public string Normal { get; set; } = string.Empty;
    public string Orm { get; set; } = string.Empty;
}

// Explicit slot/role rows keep an image used for both colour and data from
// inheriting the first cook's colour space. All paths are sidecar-relative.
public sealed record ModelTextureBinding(int Slot, int Role, string Texture);
public sealed record ModelDependencies(int Version, int SmatVersion, List<ModelTextureBinding> Textures);

/// <summary>
/// JSON sidecar written by ContentTools (ContentTools.cpp::write_model_sidecar)
/// alongside the cooked .mesh. The editor reads this to display a model's
/// submeshes in the Content Browser and to locate the source-referenced
/// textures that must travel with the asset into the project.
/// </summary>
public sealed class ModelSidecar
{
    public int Version { get; set; } = 1;
    public string Source { get; set; } = string.Empty;
    public string Mesh { get; set; } = string.Empty;
    public List<ModelMaterialEntry> Materials { get; set; } = new();
    public List<ModelSubmeshEntry> Submeshes { get; set; } = new();
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public JsonElement? Scene { get; set; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public ModelDependencies? Dependencies { get; set; }

    internal int? ExpectedSmatVersion => Dependencies?.SmatVersion ??
        (Scene is { } scene && scene.TryGetProperty("smatVersion", out var version) ? version.GetInt32() : null);

    internal bool IsDirectXNormal(int slot) => Scene is { } scene &&
        scene.TryGetProperty("materials", out var materials) && slot < materials.GetArrayLength() &&
        materials[slot].TryGetProperty("normalConvention", out var value) && value.GetString() == "DirectX";

    // Keep opt-in behaviour for legacy assets. A project-local dependency
    // table is an explicit request for slot binding even outside diagnostics.
    internal static bool UseSlots(string? sidecar, bool allowLegacy = true) =>
        allowLegacy && Environment.GetEnvironmentVariable("PRIMAL_MODEL_MATERIALS") == "1" ||
        (sidecar?.EndsWith(".model.json", StringComparison.OrdinalIgnoreCase) == true && Load(sidecar)?.Dependencies != null);

    /// <summary>
    /// Inverse of ContentTools/ContentTools.cpp::derive_sidecar_path:
    /// given a "&lt;name&gt;.model.json" sidecar, return the sibling
    /// "&lt;name&gt;.mesh" cooked file. We must strip the ".model.json"
    /// suffix as a whole — splitting on Path.GetExtension will not work
    /// because the engine's name uses two extensions (ChangeExtension
    /// would yield "foo.model.mesh").
    /// </summary>
    public static string SiblingMeshPath(string sidecarPath)
    {
        const string suffix = ".model.json";
        if (sidecarPath.EndsWith(suffix, StringComparison.OrdinalIgnoreCase))
            return sidecarPath.Substring(0, sidecarPath.Length - suffix.Length) + ".mesh";
        return Path.ChangeExtension(sidecarPath, ".mesh");
    }

    public static ModelSidecar? Load(string sidecarPath)
    {
        if (string.IsNullOrEmpty(sidecarPath) || !File.Exists(sidecarPath)) return null;
        try
        {
            using var fs = File.OpenRead(sidecarPath);
            var doc = JsonSerializer.Deserialize<ModelSidecar>(fs, JsonOptions);
            return doc;
        }
        catch (Exception ex)
        {
            PrimalEditor_Avalonia.Common.Logger.Warning(
                $"ModelSidecar: failed to parse {sidecarPath}: {ex.Message}");
            return null;
        }
    }

    public void Save(string sidecarPath)
    {
        var dir = Path.GetDirectoryName(sidecarPath);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        using var fs = File.Create(sidecarPath);
        JsonSerializer.Serialize(fs, this, JsonOptions);
    }

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
    };
}
