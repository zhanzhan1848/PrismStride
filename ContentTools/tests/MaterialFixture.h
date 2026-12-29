#pragma once

#include <fbxsdk.h>
#include <filesystem>

// The SDK writes a real, editable FBX. Its locations are in centimetres,
// independent of the metre-based glTF authoring code and expected manifest.
namespace material_fixture
{
    template<class T>
    void property(FbxObject* owner, const char* name, const FbxDataType& type, const T& value)
    {
        auto p = FbxProperty::Create(owner, type, name);
        p.ModifyFlag(FbxPropertyFlags::eUserDefined, true);
        p.Set(value);
    }

    inline void build(FbxScene* scene, const std::filesystem::path& directory, bool errors)
    {
        auto& settings = scene->GetGlobalSettings();
        settings.SetSystemUnit(FbxSystemUnit::cm);
        settings.SetAxisSystem(FbxAxisSystem::MayaYUp);
        settings.SetAmbientColor(FbxColor(.03, .04, .05));
        auto* root = scene->GetRootNode();
        auto* rig = FbxNode::Create(scene, "Rig");
        root->AddChild(rig);
        rig->LclTranslation.Set(FbxDouble3(25, 0, 0));
        auto* panels = FbxNode::Create(scene, "Panels");
        rig->AddChild(panels);
        panels->LclTranslation.Set(FbxDouble3(-25, 0, 0));
        panels->LclScaling.Set(FbxDouble3(-1, 1, 1));
        property(panels, "PrismFixture", FbxBoolDT, true);

        auto texture = [&](FbxProperty channel, const char* file) {
            auto* t = FbxFileTexture::Create(scene, file);
            t->SetFileName((directory / file).string().c_str());
            t->SetRelativeFileName(file);
            t->UVSet.Set(FbxString("UV0"));
            channel.ConnectSrcObject(t);
        };
        auto* paint = FbxSurfacePhong::Create(scene, "Paint");
        panels->AddMaterial(paint);
        paint->Diffuse.Set(FbxDouble3(.25, .5, .75));
        paint->DiffuseFactor.Set(1);
        texture(paint->Diffuse, errors ? "missing.png" : "paint.png");
        texture(paint->NormalMap, "tilt.png");
        texture(paint->Specular, errors ? "gloss.png" : "packed.png");
        property(paint, "PrismNormalConvention", FbxStringDT, FbxString("DirectX"));
        if (!errors)
            property(paint, "PrismSpecularChannels", FbxStringDT, FbxString("ORM"));

        auto* glow = FbxSurfacePhong::Create(scene, "Glow");
        panels->AddMaterial(glow);
        glow->Diffuse.Set(FbxDouble3(1, 1, 1));
        glow->DiffuseFactor.Set(1);
        texture(glow->Diffuse, "cutout.png");
        texture(glow->Emissive, "emission.png");
        glow->Emissive.Set(FbxDouble3(1, .5, .25));
        glow->EmissiveFactor.Set(4);
        glow->TransparencyFactor.Set(.25);
        property(glow, "PrismAlphaMode", FbxStringDT, FbxString("MASK"));
        property(glow, "PrismAlphaCutoff", FbxDoubleDT, .4);
        property(glow, "PrismDoubleSided", FbxBoolDT, true);

        auto* mesh = FbxMesh::Create(scene, "Pair");
        panels->SetNodeAttribute(mesh);
        mesh->InitControlPoints(8);
        auto* uv = mesh->CreateElementUV("UV0");
        uv->SetMappingMode(FbxLayerElement::eByControlPoint);
        uv->SetReferenceMode(FbxLayerElement::eDirect);
        auto* materials = mesh->CreateElementMaterial();
        materials->SetMappingMode(FbxLayerElement::eByPolygon);
        materials->SetReferenceMode(FbxLayerElement::eIndexToDirect);
        for (int slot = 0; slot < 2; ++slot) {
            const int x = slot ? 20 : -200;
            const int first = slot * 4;
            for (int i = 0; i < 4; ++i) {
                const int u = i == 1 || i == 2;
                const int v = i >= 2;
                mesh->SetControlPointAt(FbxVector4(x + u * 180, v * 160 - 80, 0), first + i);
                uv->GetDirectArray().Add(FbxVector2(slot ? 1 - u : u, v));
            }
            for (int j = 1; j <= 2; ++j) {
                mesh->BeginPolygon(slot, -1, -1, false);
                mesh->AddPolygon(first);
                mesh->AddPolygon(first + j);
                mesh->AddPolygon(first + j + 1);
                mesh->EndPolygon();
            }
        }
        auto* point = FbxLight::Create(scene, "Point");
        point->LightType.Set(FbxLight::ePoint);
        point->Intensity.Set(40);
        point->Color.Set(FbxDouble3(1, .75, .5));
        point->EnableFarAttenuation.Set(true);
        point->FarAttenuationEnd.Set(800);
        if (!errors)
            property(point, "PrismLightUnit", FbxStringDT, FbxString("cd"));
        auto* lamp = FbxNode::Create(scene, "Lamp");
        root->AddChild(lamp);
        lamp->SetNodeAttribute(point);
        lamp->LclTranslation.Set(FbxDouble3(100, 100, -200));
        auto* sun = FbxLight::Create(scene, "Directional");
        sun->LightType.Set(FbxLight::eDirectional);
        sun->Intensity.Set(2);
        sun->Color.Set(FbxDouble3(.5, .75, 1));
        property(sun, "PrismLightUnit", FbxStringDT, FbxString("lx"));
        auto* sky = FbxNode::Create(scene, "Sun");
        root->AddChild(sky);
        sky->SetNodeAttribute(sun);
        sky->LclRotation.Set(FbxDouble3(90, 0, 0)); // FBX -Y to glTF -Z.
    }
}
