#include "FbxImporter.h"
#include "Geometry.h"
#include "SceneImport.h"
#include "SkeletalTypes.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

#if !defined(ENABLE_FBX_SDK) || ENABLE_FBX_SDK

/// <summary>
/// IF you gey any compilation or linker errors than make sure that
/// 1) FBX SDK 2020.2 or later is installed on your system
/// 2) the include path to fbxsdk.h is added to "Additional Include Directories" (compiler settings)
/// 3) the library paths in the following section point to the correct location
/// </summary>

#if _DEBUG
#pragma comment(lib, "C:\\Program Files\\Autodesk\\FBX\\FBX SDK\\2020.3.4\\lib\\vs2022\\x64\\debug\\libfbxsdk-md.lib")
#pragma comment(lib, "C:\\Program Files\\Autodesk\\FBX\\FBX SDK\\2020.3.4\\lib\\vs2022\\x64\\debug\\libxml2-md.lib")
#pragma comment(lib, "C:\\Program Files\\Autodesk\\FBX\\FBX SDK\\2020.3.4\\lib\\vs2022\\x64\\debug\\zlib-md.lib")
#else
#pragma comment(lib, "C:\\Program Files\\Autodesk\\FBX\\FBX SDK\\2020.3.4\\lib\\vs2022\\x64\\release\\libfbxsdk-md.lib")
#pragma comment(lib, "C:\\Program Files\\Autodesk\\FBX\\FBX SDK\\2020.3.4\\lib\\vs2022\\x64\\release\\libxml2-md.lib")
#pragma comment(lib, "C:\\Program Files\\Autodesk\\FBX\\FBX SDK\\2020.3.4\\lib\\vs2022\\x64\\release\\zlib-md.lib")
#endif //_DEBUG
// LINK4099 PDB not found warnings can be resolved either by installing FBX SDK PDBs (separate download) or
// by disabling this warning in linker options (Linker command line: /ignore:4099).

namespace prism::tools
{
	namespace
	{
		std::mutex						fbx_mutex{};

		template<class T>
		T property(FbxObject* object, const char* name, T fallback)
		{
			const auto prop = object->FindProperty(name);
			return prop.IsValid() ? prop.Get<T>() : fallback;
		}

		ImportedScene::Color rgb(const FbxDouble3& value)
		{
			return {float(value[0]), float(value[1]), float(value[2])};
		}

		int record_node(ImportedScene& scene, FbxNode* node, int parent)
		{
			auto matrix = [&](const FbxAMatrix& source) {
				ImportedScene::Matrix result{};
				for (int i = 0; i < 16; ++i)
					result[i] = float(source.Get(i / 4, i % 4)) * (i >= 12 && i < 15 ? scene.metersPerUnit : 1.f);
				return result;
			};
			const auto index = int(scene.nodes.size());
			auto& n = scene.nodes.emplace_back();
			n.name = node->GetName();
			n.parent = parent;
			n.local = matrix(node->EvaluateLocalTransform());
			n.world = matrix(node->EvaluateGlobalTransform());
			n.fixture = property(node, "PrismFixture", false);
			if (auto* source = node->GetLight())
			{
				ImportedScene::Light light{};
				light.node = index;
				switch (source->LightType.Get())
				{
				case FbxLight::ePoint: light.type = "point"; break;
				case FbxLight::eDirectional: light.type = "directional"; break;
				case FbxLight::eSpot:
					light.type = "spot";
					// FBX full cone degrees to punctual half angles in radians.
					light.innerCone = float(source->InnerAngle.Get() * 0.008726646259971648);
					light.outerCone = float(source->OuterAngle.Get() * 0.008726646259971648);
					break;
				case FbxLight::eArea: light.type = "area"; break;
				case FbxLight::eVolume: light.type = "volume"; break;
				}
				light.forwardAxis = light.type == "point" ? 2 : 1;
				light.color = rgb(source->Color.Get());
				light.intensity = float(source->Intensity.Get());
				light.unit = property(source, "PrismLightUnit", FbxString("unknown")).Buffer();
				if (source->EnableFarAttenuation.Get())
					light.range = float(source->FarAttenuationEnd.Get()) * scene.metersPerUnit;
				scene.lights.push_back(std::move(light));
			}
			return index;
		}
	} // anonymous namespace

	bool fbx_context::initialize_fbx()
	{
		assert(!is_valid());

		_fbx_manager = FbxManager::Create();
		if (!_fbx_manager)
		{
			return false;
		}

		FbxIOSettings* ios{ FbxIOSettings::Create(_fbx_manager, IOSROOT) };
		assert(ios);
		_fbx_manager->SetIOSettings(ios);
		return true;
	}

	void fbx_context::load_fbx_file(const char* file)
	{
		assert(_fbx_manager && !_fbx_scene);
		_source_directory = std::filesystem::absolute(std::filesystem::u8path(file)).parent_path().lexically_normal();
		_fbx_scene = FbxScene::Create(_fbx_manager, "Importer Scene");
		if (!_fbx_scene)
		{
			return;
		}

		FbxImporter* importer{ FbxImporter::Create(_fbx_manager, "Importer") };
		if (importer && _scene->authored)
			importer->SetEmbeddingExtractionFolder(_scene->authored->extracted.string().c_str());
		if (!(importer &&
			importer->Initialize(file, -1, _fbx_manager->GetIOSettings()) &&
			importer->Import(_fbx_scene)))
		{
			return;
		}

		importer->Destroy();

		// Get Scene scale in meters
		_scene_scale = (f32)_fbx_scene->GetGlobalSettings().GetSystemUnit().GetConversionFactorTo(FbxSystemUnit::m);
		if (_scene->authored)
		{
			auto& settings = _fbx_scene->GetGlobalSettings();
			if (settings.GetAxisSystem() != FbxAxisSystem::MayaYUp)
				FbxAxisSystem::MayaYUp.ConvertScene(_fbx_scene);
			auto& result = *_scene->authored;
			result.format = "fbx";
			result.metersPerUnit = _scene_scale;
			const auto ambient = settings.GetAmbientColor();
			result.ambient = {float(ambient.mRed), float(ambient.mGreen), float(ambient.mBlue)};
		}
	}

	void fbx_context::get_meshes(FbxNode * node, utl::vector<mesh>& meshes, u32 lod_id, f32 lod_threshold, int parent)
	{
		assert(node && lod_id != u32_invalid_id);
		const int index = _scene->authored ? record_node(*_scene->authored, node, parent) : -1;
		bool is_lod_group{ false };

		if (const s32 num_attributes{ node->GetNodeAttributeCount() })
		{
			for (s32 i{ 0 }; i < num_attributes; ++i)
			{
				FbxNodeAttribute* attribute{ node->GetNodeAttributeByIndex(i) };
				const FbxNodeAttribute::EType attribute_type{ attribute->GetAttributeType() };
				if (attribute_type == FbxNodeAttribute::eMesh)
				{
					get_mesh(attribute, meshes, lod_id, lod_threshold, index);
				}
				else if (attribute_type == FbxNodeAttribute::eLODGroup)
				{
					get_lod_group(attribute, index);
					is_lod_group = true;
				}
			}
		}

		if (!is_lod_group)
		{
			if (const s32 num_children{ node->GetChildCount() })
			{
				for (s32 i{ 0 }; i < num_children; ++i)
				{
					get_meshes(node->GetChild(i), meshes, lod_id, lod_threshold, index);
				}
			}
		}
	}

	void fbx_context::get_mesh(FbxNodeAttribute* attribute, utl::vector<mesh>& meshes, u32 lod_id, f32 lod_threshold, int index)
	{
		assert(attribute);
		FbxMesh* fbx_mesh{ (FbxMesh*)attribute };
		
		if (fbx_mesh->RemoveBadPolygons() < 0) return;

		// Triangulate the mesh if needed.
		FbxGeometryConverter gc{ _fbx_manager };
		fbx_mesh = (FbxMesh*)gc.Triangulate(fbx_mesh, true);
		if (!fbx_mesh || fbx_mesh->RemoveBadPolygons() < 0) return;

		FbxNode *const node{ fbx_mesh->GetNode() };

		mesh m;
		m.lod_id = lod_id;
		m.lod_threshold = lod_threshold;
		m.name = (node->GetName()[0] != '\0') ? node->GetName() : fbx_mesh->GetName();

		if (get_mesh_data(fbx_mesh, m))
		{
			if (index >= 0)
			{
				auto& part = _scene->authored->nodes[index];
				if (m.material_indices.empty()) part.addPart(-1, u32(m.raw_indices.size() / 3));
				for (const auto slot : m.material_indices)
					part.addPart(slot == u32_invalid_id ? -1 : int(slot), 1);
			}
			meshes.emplace_back(m);
			_progression->callback(_progression->value(), _progression->max_value() + 1);
		}
	}

	void fbx_context::get_lod_group(FbxNodeAttribute* attribute, int parent)
	{
		assert(attribute);

		FbxLODGroup * lod_grp{ (FbxLODGroup*)attribute };
		FbxNode *const node{ lod_grp->GetNode() };
		lod_group lod{};
		lod.name = (node->GetName()[0] != '\0') ? node->GetName() : lod_grp->GetName();
		// NOTE: number of LODs is exclusive the base mesh (LOD 0)
		const s32 num_nodes{ node->GetChildCount() };
		assert(num_nodes > 0 && lod_grp->GetNumThresholds() <= (num_nodes - 1));

		for (s32 i{ 0 }; i < num_nodes; ++i)
		{
			f32 lod_threshold{ -1.f };
			if (i > 0)
			{
				FbxDistance threshold;
				lod_grp->GetThreshold(i - 1, threshold);
				lod_threshold = threshold.value() * _scene_scale;
			}
			get_meshes(node->GetChild(i), lod.meshes, (u32)lod.meshes.size(), lod_threshold, parent);
		}

		if (lod.meshes.size()) _scene->lod_groups.emplace_back(lod);
	}

	void fbx_context::process_materials()
	{
		const s32 material_count{ _fbx_scene->GetMaterialCount() };
		for (s32 i{ 0 }; i < material_count; ++i)
		{
			FbxSurfaceMaterial* fbx_material{ _fbx_scene->GetMaterial(i) };
			if (!fbx_material) continue;
			if (_material_map.find(fbx_material) != _material_map.end()) continue;

			material m;
			m.name = fbx_material->GetName();
			_material_map[fbx_material] = (u32)_scene->materials.size();

			ImportedScene::Material desc;
			auto texture = [&](const char* propertyName, const char* role, const char* channels) -> std::string {
				auto prop = fbx_material->FindProperty(propertyName);
				auto* image = prop.IsValid() ? prop.GetSrcObject<FbxFileTexture>(0) : nullptr;
				if (!image) return {};
				const char* relative = image->GetRelativeFileName();
				std::string filename = image->GetFileName();
				std::replace(filename.begin(), filename.end(), '\\', '/');
				const auto path = std::filesystem::u8path(filename).lexically_normal();
				std::string uri = relative && *relative ? relative : path.generic_string();
				std::replace(uri.begin(), uri.end(), '\\', '/');
				// Some SDK exports prefix a same-directory relative URI with '/'.
				// After moving the model, FileName can still name the old directory.
				// Keep the relative reference even when its target is missing.
				if (relative && relative[0] && uri[0] == '/')
				{
					const auto local = std::filesystem::u8path(uri.substr(1));
					if ((!local.has_parent_path() && local == path.filename()) ||
						path.lexically_relative(_source_directory) == local)
						uri.erase(0, 1);
				}
				bool embedded = false;
				if (_scene->authored)
				{
					const auto& root = _scene->authored->extracted;
					const auto local = path.lexically_relative(root);
					if (!local.empty() && *local.begin() != ".." && file_exists(path.string().c_str()))
					{
						embedded = true;
						uri = (root.filename() / local).generic_string();
					}
				}
				desc.textures.push_back({role, uri, channels, 0, embedded, image->UVSet.Get().Buffer()});
				return uri;
			};

			m.diffuse_texture = texture(FbxSurfaceMaterial::sDiffuse, "diffuse", "RGBA");
			m.normal_texture = texture(FbxSurfaceMaterial::sNormalMap, "normal", "XYZ");
			const auto channels = property(fbx_material, "PrismSpecularChannels", FbxString());
			if (channels == "ORM")
				m.surface.orm_texture = texture(FbxSurfaceMaterial::sSpecular, "orm", "RGB");
			else
				texture(FbxSurfaceMaterial::sSpecular, "specular", "RGB");

			desc.normalConvention = property(fbx_material, "PrismNormalConvention", FbxString("OpenGL")).Buffer();
			desc.baseColor = rgb(property(fbx_material, FbxSurfaceMaterial::sDiffuse, FbxDouble3(1, 1, 1)));
			const auto diffuseFactor = float(property(fbx_material, FbxSurfaceMaterial::sDiffuseFactor, 1.));
			for (auto& c : desc.baseColor) c *= diffuseFactor;
			auto& surface = m.surface;
			surface.emission_texture = texture(FbxSurfaceMaterial::sEmissive, "emission", "RGB");
			surface.emission = rgb(property(fbx_material, FbxSurfaceMaterial::sEmissive, FbxDouble3(0, 0, 0)));
			if (!surface.emission_texture.empty() || surface.emission != ImportedScene::Color{})
				surface.strength = std::max(0.f, float(property(fbx_material, FbxSurfaceMaterial::sEmissiveFactor, 1.)));
			surface.opacity = std::clamp(1.f - float(property(fbx_material, FbxSurfaceMaterial::sTransparencyFactor, 0.)), 0.f, 1.f);
			surface.masked = property(fbx_material, "PrismAlphaMode", FbxString()) == "MASK";
			surface.cutoff = std::clamp(float(property(fbx_material, "PrismAlphaCutoff", .5)), 0.f, 1.f);
			surface.two_sided = property(fbx_material, "PrismDoubleSided", false);
			if (_scene->authored) _scene->authored->materials.push_back(std::move(desc));
			_scene->materials.emplace_back(m);
		}
	}

	bool fbx_context::get_mesh_data(FbxMesh* fbx_mesh, mesh & m)
	{
		assert(fbx_mesh);

		FbxNode *const node{ fbx_mesh->GetNode() };
		FbxAMatrix geometricTransform;

		geometricTransform.SetT(node->GetGeometricTranslation(FbxNode::eDestinationPivot));
		geometricTransform.SetR(node->GetGeometricRotation(FbxNode::eDestinationPivot));
		geometricTransform.SetS(node->GetGeometricScaling(FbxNode::eDestinationPivot));

		FbxAMatrix transform{ node->EvaluateGlobalTransform() * geometricTransform };
		FbxAMatrix inverse_transpose{ transform.Inverse().Transpose() };

		const s32 num_polys{ fbx_mesh->GetPolygonCount() };
		if (num_polys <= 0) return false;

		// Get vertices
		const s32 num_vertices{ fbx_mesh->GetControlPointsCount() };
		FbxVector4* vertices{ fbx_mesh->GetControlPoints() };
		const s32 num_indices{ fbx_mesh->GetPolygonVertexCount() };
		s32* indices{ fbx_mesh->GetPolygonVertices() };

		assert(num_vertices > 0 && vertices && num_indices > 0 && indices);
		if (!(num_vertices > 0 && vertices && num_indices > 0 && indices)) return false;

		m.raw_indices.resize(num_indices);
		utl::vector vertex_ref(num_vertices, u32_invalid_id);

		for (s32 i{ 0 }; i < num_indices; ++i)
		{
			const u32 v_idx{ (u32)indices[i] };
			// Did we encounter this vertex before? If so, just add its index.
			// If not, add the vertex and a new index.
			if (vertex_ref[v_idx] != u32_invalid_id)
			{
				m.raw_indices[i] = vertex_ref[v_idx];
			}
			else
			{
				FbxVector4 v = transform.MultT(vertices[v_idx]) * _scene_scale;
				m.raw_indices[i] = (u32)m.positions.size();
				vertex_ref[v_idx] = m.raw_indices[i];
				m.positions.emplace_back(math::v3{ (f32)v[0], (f32)v[1], (f32)v[2] });
			}
		}

		assert(m.raw_indices.size() % 3 == 0);

		// Get material index per polygon
		assert(num_polys > 0);
		if (const auto* mapping = fbx_mesh->GetElementMaterial())
		{
			const auto& slots = mapping->GetIndexArray();
			for (s32 i{ 0 }; i < num_polys; ++i)
			{
				const int entry = mapping->GetMappingMode() == FbxLayerElement::eAllSame ? 0 : i;
				const int slot = entry < slots.GetCount() ? slots.GetAt(entry) : -1;
				auto* material = slot >= 0 && slot < node->GetMaterialCount() ? node->GetMaterial(slot) : nullptr;
				u32 global_material_index{ u32_invalid_id };
				if (material) {
					auto it{ _material_map.find(material) };
					if (it != _material_map.end()) {
						global_material_index = it->second;
					}
				}

				m.material_indices.emplace_back(global_material_index);
				if (std::find(m.material_used.begin(), m.material_used.end(), global_material_index) == m.material_used.end())
				{
					m.material_used.emplace_back(global_material_index);
				}
			}
		}

		// Importing normals is ON by default
		const bool import_normals{ !_scene_data->settings.calculate_normals };
		// Importing tangents is OFF by default
		const bool import_tangents{ !_scene_data->settings.calculate_tangents };

		// Import normals
		if (import_normals)
		{
			FbxArray<FbxVector4> normals;
			// Calculate normals using FBX's built-in method, but only if no normal data is already there.
			if (fbx_mesh->GenerateNormals() &&
				fbx_mesh->GetPolygonVertexNormals(normals) && normals.Size() > 0)
			{
				const s32 num_normals{ normals.Size() };
				for (s32 i{ 0 }; i < num_normals; ++i)
				{
					FbxVector4 n{ inverse_transpose.MultT(normals[i]) };
					n.Normalize();
					m.normals.emplace_back(math::v3{ (f32)n[0], (f32)n[1], (f32)n[2] });
				}
			}
			else
			{
				// something went wrong wtith importing normals from FBX.
				// Fall back to our normal calculation method
				_scene_data->settings.calculate_normals = true;
			}
		}

		// Import tangents
		if (import_tangents)
		{
			FbxLayerElementArrayTemplate<FbxVector4>* tangents{ nullptr };
			// Calculate tangents using FBX's built-in method, but only if no tangents data is already there.
			if (fbx_mesh->GenerateTangentsData() &&
				fbx_mesh->GetTangents(&tangents) &&
				tangents && tangents->GetCount() > 0)
			{
				const s32 num_tangent{ tangents->GetCount() };
				for (s32 i{ 0 }; i < num_tangent; ++i)
				{
					FbxVector4 t{ tangents->GetAt(i) };
					const f32 handedness{ (f32)t[3] };
					t[3] = 0.0;
					t = transform.MultT(t);
					t.Normalize();
					m.tangents.emplace_back(math::v4{ (f32)t[0], (f32)t[1], (f32)t[2], handedness });
				}
			}
			else
			{
				// something went wrong wtith importing tangents from FBX.
				// Fall back to our tangents calculation method
				_scene_data->settings.calculate_tangents = true;
			}
		}

		// Import UVs
		FbxStringList uv_names;
		fbx_mesh->GetUVSetNames(uv_names);
		const s32 uv_set_count{ uv_names.GetCount() };
		if (auto* authored = _scene->authored)
		{
			for (const auto slot : m.material_used)
			{
				if (slot == u32_invalid_id) continue;
				for (auto& texture : authored->materials[slot].textures)
				{
					const int set = uv_names.FindIndex(texture.uvSet.c_str());
					if (set >= 0) texture.uv = u32(set);
				}
			}
		}
		// NOTE: it's ok if we don't have a uv set. For example , some emissive objects don't need a uv map
		m.uv_sets.resize(uv_set_count);

		for (s32 i{ 0 }; i < uv_set_count; ++i)
		{
			FbxArray<FbxVector2> uvs;
			if (fbx_mesh->GetPolygonVertexUVs(uv_names.GetStringAt(i), uvs))
			{
				const s32 num_uvs{ uvs.Size() };
				for (s32 j{ 0 }; j < num_uvs; ++j)
				{
					m.uv_sets[i].emplace_back(math::v2{ (f32)uvs[j][0], (f32)uvs[j][1] });
				}
			}
		}

		// character-animation S1: skinned meshes carry their FbxSkin deformer
		// into the per-control-point tables (aligned with the deduped
		// positions: control point i ↔ position slot i via vertex_ref).
		if (_import_skin && !extract_skin(fbx_mesh, m))
		{
			return false;
		}

		return true;
	}

	bool fbx_context::extract_skin(FbxMesh* fbx_mesh, mesh& m)
	{
		assert(fbx_mesh && _import_skin);
		const s32 num_control_points{ fbx_mesh->GetControlPointsCount() };
		if (num_control_points <= 0)
		{
			std::cerr << "FbxImporter: skinned mesh has no control points\n";
			return false;
		}

		// Joint identity at this layer = cluster index within the FIRST
		// FbxSkin deformer (skin-local, like glTF's JOINTS_0 indexing into
		// skin.joints). The skeletal wrapper maps cluster index → skeleton
		// joint by re-walking the same deterministic deformer order.
		struct influence
		{
			u32 cluster{ u32_invalid_id };
			double weight{ 0.0 };
		};
		std::vector<std::vector<influence>> per_point((size_t)num_control_points);

		s32 skin_deformer_index{ -1 };
		const s32 deformer_count{ fbx_mesh->GetDeformerCount() };
		for (s32 di{ 0 }; di < deformer_count; ++di)
		{
			FbxDeformer* deformer{ fbx_mesh->GetDeformer(di) };
			if (!deformer || deformer->GetDeformerType() != FbxDeformer::eSkin) continue;
			if (skin_deformer_index >= 0)
			{
				std::cerr << "FbxImporter: mesh '" << m.name
						  << "' has more than one FbxSkin deformer (unsupported)\n";
				_skin_error = skeletal_error_code::unsupported_feature;
				return false;
			}
			skin_deformer_index = di;
			FbxSkin* skin{ (FbxSkin*)deformer };
			const u32 cluster_total{ (u32)skin->GetClusterCount() };
			for (u32 ci{ 0 }; ci < cluster_total; ++ci)
			{
				FbxCluster* cluster{ skin->GetCluster((s32)ci) };
				if (!cluster) continue;
				const s32 point_count{ cluster->GetControlPointIndicesCount() };
				const s32* indices{ cluster->GetControlPointIndices() };
				const double* weights{ cluster->GetControlPointWeights() };
				if (!indices || !weights) continue;
				for (s32 i{ 0 }; i < point_count; ++i)
				{
					const s32 pi{ indices[i] };
					if (pi < 0 || pi >= num_control_points)
					{
						std::cerr << "FbxImporter: mesh '" << m.name << "' cluster " << ci
								  << " references control point " << pi << " out of range\n";
						_skin_error = skeletal_error_code::joint_index_out_of_range;
						return false;
					}
					const double w{ weights[i] };
					if (!(w > 0.0) || !std::isfinite((f32)w)) continue;	// 零权不占 4 槽
					per_point[(size_t)pi].emplace_back(influence{ ci, w });
				}
			}
		}
		if (skin_deformer_index < 0)
		{
			// 非蒙皮网格（场景里的静态附件）合法：表留空走静态路径。
			return true;
		}

		m.skin_weights.resize((u32)num_control_points);
		m.skin_joints.resize((u32)num_control_points);
		for (s32 pi{ 0 }; pi < num_control_points; ++pi)
		{
			auto& list{ per_point[(size_t)pi] };
			// top-4 by weight (stable → cluster order breaks ties); weights
			// normalized over the retained four (contract §1).
			std::stable_sort(list.begin(), list.end(),
				[](const influence& a, const influence& b) { return a.weight > b.weight; });
			if (list.size() > 4) list.resize(4);
			double sum{ 0.0 };
			for (const influence& inf : list) sum += inf.weight;
			if (list.empty() || sum <= 0.0)
			{
				std::cerr << "FbxImporter: mesh '" << m.name << "' control point " << pi
						  << " has no positive skin weights\n";
				_skin_error = skeletal_error_code::weights_invalid;
				return false;
			}

			f32 w_arr[4]{};
			u32 j_arr[4]{ u32_invalid_id, u32_invalid_id, u32_invalid_id, u32_invalid_id };
			for (u32 c{ 0 }; c < list.size() && c < 4; ++c)
			{
				w_arr[c] = (f32)(list[c].weight / sum);
				j_arr[c] = list[c].cluster;
			}
			m.skin_weights[pi] = skeletal_math::make_v4(w_arr);
			m.skin_joints[pi] = skeletal_math::make_u32v4(j_arr);
		}
		return true;
	}

	void fbx_context::get_scene(FbxNode* root)
	{
		assert(is_valid());

		process_materials();

		if (!root)
		{
			root = _fbx_scene->GetRootNode();
			if (!root) return;
		}

		const s32 num_nodes{ root->GetChildCount() };
		if (_scene_data->settings.coalesce_meshes)
		{
			lod_group lod{};
			for (s32 i{ 0 }; i < num_nodes; ++i)
			{
				FbxNode* node{ root->GetChild(i) };
				if (!node) continue;

				get_meshes(node, lod.meshes, 0, -1.f);
			}

			if (lod.meshes.size())
			{
				lod.name = lod.meshes[0].name;
				mesh combined_mesh{};
				if (coalesce_meshes(lod, combined_mesh, _progression))
				{
					lod.meshes.clear();
					lod.meshes.emplace_back(combined_mesh);
				}
				_scene->lod_groups.emplace_back(lod);
			}
		}
		else
		{
			for (s32 i{ 0 }; i < num_nodes; ++i)
			{
				FbxNode* node{ root->GetChild(i) };
				if (!node) continue;

				lod_group lod{};
				get_meshes(node, lod.meshes, 0, -1.f);
				if (lod.meshes.size())
				{
					lod.name = lod.meshes[0].name;
					_scene->lod_groups.emplace_back(lod);
				}

			}
		}
	}

	EDITOR_INTERFACE void ImportFbx(const char* file, scene_data* data, progression::progress_callback callback)
	{
		import_fbx_scene(file, data, callback, nullptr);
	}

	void import_fbx_scene(const char* file, scene_data* data, progression::progress_callback callback, ImportedScene* authored)
	{
		assert(file && data);
		scene scene{};
		scene.authored = authored;
		progression progression{ callback };
		// NOTE: anything that involves using the FBX SDK should be single-threaded
		{
			std::lock_guard lock{ fbx_mutex };
			fbx_context fbx_context{ file, &scene, data, &progression };
			if (fbx_context.is_valid())
			{
				fbx_context.get_scene();
			}
		}
		if(scene.lod_groups.empty())
		{
			// TODO: send fasilure log message to editor
			return;
		}

		process_scene(scene, data->settings, &progression);
		pack_data(scene, *data);
	}

} // prism::tools
#else // ENABLE_FBX_SDK == 0
namespace prism::tools
{
	EDITOR_INTERFACE void ImportFbx(const char* file, scene_data* data, progression::progress_callback callback)
	{
		(void)callback;
		if (data)
		{
			data->buffer = nullptr;
			data->buffer_size = 0;
		}
		std::cerr << "ImportFbx: ContentTools was built without Autodesk FBX SDK; cannot import '"
		          << (file ? file : "") << "'. Convert to glTF/GLB/OBJ or install FBX SDK and rebuild.\n";
	}

	void import_fbx_scene(const char* file, scene_data* data, progression::progress_callback callback, ImportedScene*)
	{
		ImportFbx(file, data, callback);
	}

	EDITOR_INTERFACE void ImportFbxSkeletal(const char* file, skeletal_import_result* out,
		progression::progress_callback callback)
	{
		(void)callback;
		if (!out) return;
		skeletal_import_result_set_error(*out, skeletal_error_code::unsupported_feature,
			file ? file : "ImportFbxSkeletal",
			"ContentTools was built without Autodesk FBX SDK; use glTF/GLB or install FBX SDK and rebuild.");
	}
} // prism::tools
#endif // !defined(ENABLE_FBX_SDK) || ENABLE_FBX_SDK
