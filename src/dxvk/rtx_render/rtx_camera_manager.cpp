/*
* Copyright (c) 2022-2024, NVIDIA CORPORATION. All rights reserved.
*
* Permission is hereby granted, free of charge, to any person obtaining a
* copy of this software and associated documentation files (the "Software"),
* to deal in the Software without restriction, including without limitation
* the rights to use, copy, modify, merge, publish, distribute, sublicense,
* and/or sell copies of the Software, and to permit persons to whom the
* Software is furnished to do so, subject to the following conditions:
*
* The above copyright notice and this permission notice shall be included in
* all copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
* THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
* FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
* DEALINGS IN THE SOFTWARE.
*/
#include "rtx_camera_manager.h"

#include "dxvk_device.h"

namespace {
  constexpr float kFovToleranceRadians = 0.001f;
}

namespace dxvk {

  namespace {
    std::string darkenedSkyeMatrixBrief(const Matrix4& m) {
      return str::format(
        "[[", m[0][0], ",", m[0][1], ",", m[0][2], ",", m[0][3],
        "],[", m[1][0], ",", m[1][1], ",", m[1][2], ",", m[1][3],
        "],[", m[2][0], ",", m[2][1], ",", m[2][2], ",", m[2][3],
        "],[", m[3][0], ",", m[3][1], ",", m[3][2], ",", m[3][3], "]]");
    }

    const char* darkenedSkyeCameraTypeName(const CameraType::Enum type) {
      switch (type) {
      case CameraType::Unknown:         return "Unknown";
      case CameraType::Main:            return "Main";
      case CameraType::Sky:             return "Sky";
      case CameraType::ViewModel:       return "ViewModel";
      case CameraType::RenderToTexture: return "RenderToTexture";
      case CameraType::Portal0:         return "Portal0";
      case CameraType::Portal1:         return "Portal1";
      case CameraType::Count:           return "Count";
      }
      return "Unknown";
    }

    void darkenedSkyeLogCameraDecision(
            const char*                    reason,
            const DrawCallState&           input,
            const DecomposeProjectionParams* projection = nullptr,
            const CameraType::Enum         cameraType = CameraType::Unknown) {
      static uint32_t s_count = 0;
      if (s_count++ >= 96) {
        return;
      }

      std::string projectionInfo;
      if (projection != nullptr) {
        projectionInfo = str::format(
          " fov=", projection->fov,
          " aspect=", projection->aspectRatio,
          " near=", projection->nearPlane,
          " far=", projection->farPlane,
          " shearX=", projection->shearX,
          " shearY=", projection->shearY,
          " isLHS=", projection->isLHS);
      }

      Logger::info(str::format(
        "[DarkenedSkye-CameraDiag] cameraDecision sample=", s_count - 1,
        " reason=", reason,
        " cameraType=", darkenedSkyeCameraTypeName(cameraType),
        projectionInfo,
        " drawId=", input.drawCallID,
        " drawingToRTT=", input.isDrawingToRaytracedRenderTarget,
        " usingRTT=", input.isUsingRaytracedRenderTarget,
        " worldIdentity=", isIdentityExact(input.getTransformData().objectToWorld),
        " objectToViewIdentity=", isIdentityExact(input.getTransformData().objectToView),
        " viewIdentity=", isIdentityExact(input.getTransformData().worldToView),
        " projectionIdentity=", isIdentityExact(input.getTransformData().viewToProjection),
        " W=", darkenedSkyeMatrixBrief(input.getTransformData().objectToWorld),
        " OV=", darkenedSkyeMatrixBrief(input.getTransformData().objectToView),
        " V=", darkenedSkyeMatrixBrief(input.getTransformData().worldToView),
        " P=", darkenedSkyeMatrixBrief(input.getTransformData().viewToProjection)));
    }
  }

  CameraManager::CameraManager(DxvkDevice* device) : CommonDeviceObject(device) {
    for (int i = 0; i < CameraType::Count; i++) {
      m_cameras[i].setCameraType(CameraType::Enum(i));
    }
  }

  bool CameraManager::isCameraValid(CameraType::Enum cameraType) const {
    assert(cameraType < CameraType::Enum::Count);
    return accessCamera(*this, cameraType).isValid(m_device->getCurrentFrameId());
  }

  void CameraManager::onFrameEnd() {
    m_lastSetCameraType = CameraType::Unknown;
    m_decompositionCache.clear();
  }

  CameraType::Enum CameraManager::processCameraData(const DrawCallState& input) {
    // If theres no real camera data here - bail
    if (isIdentityExact(input.getTransformData().viewToProjection)) {
      darkenedSkyeLogCameraDecision("identity-projection", input);
      return input.testCategoryFlags(InstanceCategories::Sky) ? CameraType::Sky : CameraType::Unknown;
    }

    switch (RtxOptions::fusedWorldViewMode()) {
    case FusedWorldViewMode::None:
      if (input.getTransformData().objectToView == input.getTransformData().objectToWorld && !isIdentityExact(input.getTransformData().objectToView)) {
        darkenedSkyeLogCameraDecision("object-to-view-equals-object-to-world", input);
        return input.testCategoryFlags(InstanceCategories::Sky) ? CameraType::Sky : CameraType::Unknown;
      }
      break;
    case FusedWorldViewMode::View:
      if (Logger::logLevel() >= LogLevel::Warn) {
        // Check if World is identity
        ONCE_IF_FALSE(isIdentityExact(input.getTransformData().objectToWorld),
                      Logger::warn("[RTX-Compatibility] Fused world-view tranform set to View but World transform is not identity!"));
      }
      break;
    case FusedWorldViewMode::World:
      if (Logger::logLevel() >= LogLevel::Warn) {
        // Check if View is identity
        ONCE_IF_FALSE(isIdentityExact(input.getTransformData().objectToView),
                      Logger::warn("[RTX-Compatibility] Fused world-view tranform set to World but View transform is not identity!"));
      }
      break;
    }

    // Get camera params
    DecomposeProjectionParams decomposeProjectionParams = getOrDecomposeProjection(input.getTransformData().viewToProjection);

    // Filter invalid cameras, extreme shearing
    static auto isFovValid = [](float fovA) {
      return fovA >= kFovToleranceRadians;
    };
    static auto areFovsClose = [](float fovA, const RtCamera& cameraB) {
      return std::abs(fovA - cameraB.getFov()) < kFovToleranceRadians;
    };

    if (std::abs(decomposeProjectionParams.shearX) > 0.01f || !isFovValid(decomposeProjectionParams.fov)) {
      ONCE(Logger::warn("[RTX] CameraManager: rejected an invalid camera"));
      darkenedSkyeLogCameraDecision("invalid-projection", input, &decomposeProjectionParams);
      return input.getCategoryFlags().test(InstanceCategories::Sky) ? CameraType::Sky : CameraType::Unknown;
    }


    auto isViewModel = [this](float fov, float maxZ, uint32_t frameId) {
      if (RtxOptions::ViewModel::enable()) {
        // Note: max Z check is the top-priority
        if (maxZ <= RtxOptions::ViewModel::maxZThreshold()) {
          return true;
        }
        if (getCamera(CameraType::Main).isValid(frameId)) {
          // FOV is different from Main camera => assume that it's a ViewModel one
          if (!areFovsClose(fov, getCamera(CameraType::Main))) {
            return true;
          }
        }
      }
      return false;
    };

    const uint32_t frameId = m_device->getCurrentFrameId();

    auto cameraType = CameraType::Main;
    if (input.isDrawingToRaytracedRenderTarget) {
      cameraType = CameraType::RenderToTexture;
    } else if (input.testCategoryFlags(InstanceCategories::Sky)) {
      cameraType = CameraType::Sky;
    } else if (isViewModel(decomposeProjectionParams.fov, input.maxZ, frameId)) {
      cameraType = CameraType::ViewModel;
    }
    
    // Check fov consistency across frames
    if (frameId > 0) {
      if (getCamera(cameraType).isValid(frameId - 1) && !areFovsClose(decomposeProjectionParams.fov, getCamera(cameraType))) {
        ONCE(Logger::warn("[RTX] CameraManager: FOV of a camera changed between frames"));
      }
    }

    auto& camera = getCamera(cameraType);
    auto cameraSequence = RtCameraSequence::getInstance();
    bool shouldUpdateMainCamera = cameraType == CameraType::Main && camera.getLastUpdateFrame() != frameId;
    bool isPlaying = RtCameraSequence::mode() == RtCameraSequence::Mode::Playback;
    bool isBrowsing = RtCameraSequence::mode() == RtCameraSequence::Mode::Browse;
    bool isCameraCut = false;
    Matrix4 worldToView = input.getTransformData().worldToView;
    Matrix4 viewToProjection = input.getTransformData().viewToProjection;
    if (isPlaying || isBrowsing) {
      if (shouldUpdateMainCamera) {
        RtCamera::RtCameraSetting setting;
        cameraSequence->getRecord(cameraSequence->currentFrame(), setting);
        isCameraCut = camera.updateFromSetting(frameId, setting, 0);

        if (isPlaying) {
          cameraSequence->goToNextFrame();
        }
      }
    } else {
      isCameraCut = camera.update(
        frameId,
        worldToView,
        viewToProjection,
        decomposeProjectionParams.fov,
        decomposeProjectionParams.aspectRatio,
        decomposeProjectionParams.nearPlane,
        decomposeProjectionParams.farPlane,
        decomposeProjectionParams.isLHS
      );
    }

    darkenedSkyeLogCameraDecision("accepted", input, &decomposeProjectionParams, cameraType);


    if (shouldUpdateMainCamera && RtCameraSequence::mode() == RtCameraSequence::Mode::Record) {
      auto& setting = camera.getSetting();
      cameraSequence->addRecord(setting);
    }

    // Register camera cut when there are significant interruptions to the view (like changing level, or opening a menu)
    if (isCameraCut && cameraType == CameraType::Main) {
      m_lastCameraCutFrameId = m_device->getCurrentFrameId();
    }
    m_lastSetCameraType = cameraType;

    return cameraType;
  }

  bool CameraManager::isCameraCutThisFrame() const {
    return m_lastCameraCutFrameId == m_device->getCurrentFrameId();
  }

  void CameraManager::processExternalCamera(CameraType::Enum type,
                                            const Matrix4& worldToView,
                                            const Matrix4& viewToProjection) {
    DecomposeProjectionParams decomposeProjectionParams = getOrDecomposeProjection(viewToProjection);

    const uint32_t frameId = m_device->getCurrentFrameId();
    auto& camera = getCamera(type);
    const bool isCameraCut = camera.update(
      frameId,
      worldToView,
      viewToProjection,
      decomposeProjectionParams.fov,
      decomposeProjectionParams.aspectRatio,
      decomposeProjectionParams.nearPlane,
      decomposeProjectionParams.farPlane,
      decomposeProjectionParams.isLHS);

    if (isCameraCut && type == CameraType::Main) {
      m_lastCameraCutFrameId = frameId;
    }
    m_lastSetCameraType = type;

    static uint32_t s_externalCameraCount = 0;
    if (s_externalCameraCount++ < 96) {
      const Vector3 position = camera.getPosition(false);
      const Vector3 direction = camera.getDirection(false);
      Logger::info(str::format(
        "[DarkenedSkye-CameraDiag] externalCameraUpdate sample=", s_externalCameraCount - 1,
        " cameraType=", darkenedSkyeCameraTypeName(type),
        " frame=", frameId,
        " valid=", camera.isValid(frameId),
        " cut=", isCameraCut,
        " fov=", decomposeProjectionParams.fov,
        " aspect=", decomposeProjectionParams.aspectRatio,
        " near=", decomposeProjectionParams.nearPlane,
        " far=", decomposeProjectionParams.farPlane,
        " isLHS=", decomposeProjectionParams.isLHS,
        " pos=(", position.x, ",", position.y, ",", position.z, ")",
        " dir=(", direction.x, ",", direction.y, ",", direction.z, ")",
        " V=", darkenedSkyeMatrixBrief(worldToView),
        " P=", darkenedSkyeMatrixBrief(viewToProjection)));
    }
  }

    DecomposeProjectionParams CameraManager::getOrDecomposeProjection(const Matrix4& viewToProjection) {
      XXH64_hash_t projectionHash = XXH64(&viewToProjection, sizeof(viewToProjection), 0);
      auto iter = m_decompositionCache.find(projectionHash);
      if (iter != m_decompositionCache.end()) {
        return iter->second;
      }

      DecomposeProjectionParams decomposeProjectionParams;
      decomposeProjection(viewToProjection, decomposeProjectionParams);
      m_decompositionCache.emplace(projectionHash, decomposeProjectionParams);
      return decomposeProjectionParams;
    }
}  // namespace dxvk
