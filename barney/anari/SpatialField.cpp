// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// std
#include <cfloat>
#include <numeric>
#include <limits>
#include <memory>
// ours
#include "Array.h"
#include "SpatialField.h"

// nanovdb
#include <nanovdb/GridHandle.h>
#include <nanovdb/HostBuffer.h>
#include <nanovdb/NanoVDB.h>
#include <nanovdb/math/Math.h>
#include "native/volume/NanoVDBHelpers.h"

// glm
#include <glm/ext/vector_float3.hpp>
#include <glm/gtx/component_wise.hpp>

namespace BARNEY_NS {
  namespace anari {
    
    SpatialField::SpatialField(BarneyGlobalState *s)
      : Object(ANARI_SPATIAL_FIELD, s)
    {}

    void SpatialField::commitRoi()
    {
      const float inf = std::numeric_limits<float>::infinity();
      m_roi = getParam<box3>("roi", box3(math::float3(-inf), math::float3(inf)));
    }

    void SpatialField::setBarneyRoi(BNScalarField sf) const
    {
      bnSetVec(sf, "roi.lower", m_roi.lower);
      bnSetVec(sf, "roi.upper", m_roi.upper);
    }

    box3 SpatialField::clipToRoi(const box3 &bounds) const
    {
      const box3 clipped(linalg::max(bounds.lower, m_roi.lower),
                         linalg::min(bounds.upper, m_roi.upper));
      for (int i = 0; i < 3; i++)
        if (clipped.lower[i] > clipped.upper[i])
          return box3{};
      return clipped;
    }

    SpatialField::~SpatialField()
    {
      cleanup();
    }

    SpatialField *SpatialField::createInstance(std::string_view subType,
                                               BarneyGlobalState *s)
    {
      // ==================================================================
      // allow plugins to override existing types by checking for
      // plugins first
      // ==================================================================
      SpatialField *fromPlugin
        = PluginInfrastructure::get()->newSpatialField(subType,s);
      if (fromPlugin)
        return fromPlugin;

      // ==================================================================
      // create hard-coded types
      // ==================================================================
      if (subType == "unstructured")
        return new UnstructuredField(s);
      if (subType == "nanovdb")
        return new NanoVDBSpatialField(s);
      if (subType == "blockStructured" || subType == "amr")
        return new BlockStructuredField(s);
      if (subType == "structuredRegular")
        return new StructuredRegularField(s);
      
      // Try to create a custom Barney scalar field by type name
      // This supports custom field types registered via ScalarFieldRegistry
      auto *customField = new CustomSpatialField(s, std::string(subType));
      if (customField->isValid()) {
        return customField;
      }
      delete customField;
      return (SpatialField *)new UnknownObject(ANARI_SPATIAL_FIELD, subType, s);
    }

    void SpatialField::markFinalized()
    {
      deviceState()->markStructuralSceneChanged();
      Object::markFinalized();
    }

    // Subtypes ///////////////////////////////////////////////////////////////////

    // StructuredRegularField //

    StructuredRegularField::StructuredRegularField(BarneyGlobalState *s)
      : SpatialField(s), m_data(this)
    {}

    void StructuredRegularField::commitParameters()
    {
      Object::commitParameters();
      m_data    = getParamObject<helium::Array3D>("data");
      m_origin  = getParam<helium::float3>("origin",  helium::float3(0.f));
      m_spacing = getParam<helium::float3>("spacing", helium::float3(1.f));
      commitRoi();
      m_dims = m_data->size();
    }

    void StructuredRegularField::finalize()
    {
      if (!m_data) {
        reportMessage(ANARI_SEVERITY_WARNING,
                      "missing required parameter 'data' on 'structuredRegular' field");
        return;
      }

      const auto dims = m_data->size();
      m_coordUpperBound = helium::float3(std::nextafterf((float)dims.x - 1, 0),
                                         std::nextafterf((float)dims.y - 1, 0),
                                         std::nextafterf((float)dims.z - 1, 0));

      //=======================================================
      // get (or create) and populate bn field
      //=======================================================

      int slot = deviceState()->slot;
      auto context = deviceState()->tether->context;

      BNScalarField sf = getBarneyScalarField();

      BNDataType barneyType;
      switch (m_data->elementType()) {
      case ANARI_FLOAT32:
        barneyType = BN_FLOAT;
        break;
      case ANARI_UFIXED8:
      case ANARI_UINT8:
        barneyType = BN_UFIXED8;
        break;
      default:
        throw std::runtime_error("scalar type not implemented ...");
      }

      BNTextureData td
        = bnTextureData3DCreate(context, slot, barneyType,
                                dims.x, dims.y, dims.z,
                                m_data->data());
      bnSetObject(sf, "textureData", td);
      bnRelease(td);
      bnSet3i(sf, "dims", dims.x, dims.y, dims.z);
      bnSetVec(sf, "gridOrigin", m_origin);
      bnSetVec(sf, "gridSpacing", m_spacing);
      setBarneyRoi(sf);
      bnCommit(sf);
    }

    bool StructuredRegularField::isValid() const
    {
      return m_data;
    }

    BNScalarField StructuredRegularField::createBarneyScalarField() const
    {
      if (!isValid())
        return {};

      int slot = deviceState()->slot;
      auto context = deviceState()->tether->context;

      BNScalarField sf = bnScalarFieldCreate(context, slot, "structured");
      return sf;
    }

    box3 StructuredRegularField::bounds() const
    {
      return isValid()
        ? clipToRoi(box3(m_origin, m_origin + ((helium::float3(m_dims) - 1.f) * m_spacing)))
        : box3{};
    }
 
    // NanoVDBSpatialField //
    NanoVDBSpatialField::NanoVDBSpatialField(BarneyGlobalState *s)
      : SpatialField(s), m_data(this)
    {
      // Even a parameterless first commit must diagnose missing data.
      markParameterChanged();
    }
  
    void NanoVDBSpatialField::commitParameters()
    {
      m_filter = getParamString("filter", "linear");
      commitRoi();
      m_data = getParamObject<Array1D>("data");
    }
  
    void NanoVDBSpatialField::finalize() try
    {
      m_valid = false;
      m_empty = true;
      m_bounds.invalidate();
      // A new native field gives every dependent volume fresh acceleration.
      cleanup();
      if (!m_data) {
        reportMessage(ANARI_SEVERITY_ERROR,
                      "NanoVDB requires an ARRAY1D UINT8 data parameter");
        return;
      }
      ANARIDataType format = m_data->elementType();
      if (format != ANARI_UINT8) {
        reportMessage(ANARI_SEVERITY_ERROR,
                      "invalid data array type encountered "
                      "in NanoVDB spatial field(%s)",
                      anari::toString(format));
        return;
      }

      if (m_data->size() < sizeof(nanovdb::GridData)) {
        reportMessage(ANARI_SEVERITY_ERROR, "Truncated NanoVDB header");
        return;
      }

      nanovdb::GridData header;
      std::memcpy(&header, m_data->data(), sizeof(header));
      if (!header.isValid()) {
        reportMessage(ANARI_SEVERITY_ERROR, "Invalid NanoVDB grid header");
        return;
      }
      if (!header.mVersion.isCompatible()) {
        reportMessage(ANARI_SEVERITY_ERROR, "Incompatible NanoVDB version");
        return;
      }
      const size_t rootSize = barney_nanovdb::fixedRootSize(header.mGridType);
      if (!rootSize) {
        reportMessage(ANARI_SEVERITY_ERROR, "Unsupported NanoVDB grid type");
        return;
      }
      if (header.mGridCount != 1 || header.mGridIndex != 0) {
        reportMessage(ANARI_SEVERITY_ERROR, "NanoVDB requires one grid");
        return;
      }
      if (header.mGridSize > m_data->size()
          || header.mGridSize < sizeof(nanovdb::GridData) + sizeof(nanovdb::TreeData)) {
        reportMessage(ANARI_SEVERITY_ERROR, "Truncated NanoVDB payload");
        return;
      }

      // HostBuffer adds alignment padding; pointer offsets must be representable.
      if (header.mGridSize > std::numeric_limits<size_t>::max()
                               - NANOVDB_DATA_ALIGNMENT
          || header.mGridSize > uint64_t(std::numeric_limits<ptrdiff_t>::max())) {
        reportMessage(ANARI_SEVERITY_ERROR, "NanoVDB allocation size overflow");
        return;
      }

      nanovdb::TreeData tree;
      std::memcpy(&tree, static_cast<const char *>(m_data->data()) + sizeof(header),
                  sizeof(tree));
      const auto rootOffset = tree.mNodeOffset[3];
      const auto treeBytes = header.mGridSize - sizeof(header);
      if (rootOffset < int64_t(sizeof(tree))
          || uint64_t(rootOffset) % NANOVDB_DATA_ALIGNMENT != 0
          || uint64_t(rootOffset) > treeBytes
          || rootSize > treeBytes - uint64_t(rootOffset)) {
        reportMessage(ANARI_SEVERITY_ERROR, "Truncated or misaligned NanoVDB root");
        return;
      }

      barney_nanovdb::validateMap(header.mMap);
      if (tree.mVoxelCount == 0) {
        m_valid = true;
        return;
      }

      nanovdb::CoordBBox indexBounds;
      std::memcpy(&indexBounds, static_cast<const char *>(m_data->data())
                  + sizeof(header) + rootOffset, sizeof(indexBounds));
      barney_nanovdb::macrocellDims(indexBounds);

      // ANARI byte arrays need not have NanoVDB alignment.
      auto hostbuffer = nanovdb::HostBuffer::create(header.mGridSize);
      std::memcpy(hostbuffer.data(), m_data->data(), header.mGridSize);

      auto gridHandle = nanovdb::GridHandle<>(std::move(hostbuffer));
      auto boundsMin = header.mWorldBBox.min();
      auto boundsMax = header.mWorldBBox.max();
      (box3&)m_bounds
        = box3(math::float3(boundsMin[0], boundsMin[1], boundsMin[2]),
               math::float3(boundsMax[0], boundsMax[1], boundsMax[2]));
      auto voxelSize = header.mVoxelSize;
      (glm::vec3&)m_voxelSize
        = glm::vec3(voxelSize[0], voxelSize[1], voxelSize[2]);

      //=======================================================
      // get (or create) and populate bn field
      //=======================================================
      int slot = deviceState()->slot;
      auto context = deviceState()->tether->context;
    
      if (!m_bnField)
        m_bnField = createBarneyScalarField();
      BNScalarField sf = m_bnField;
      std::unique_ptr<_BNData, decltype(&bnRelease)> bd(
          bnDataCreate(context, slot, BN_UINT8,
                       gridHandle.size(), gridHandle.data()), &bnRelease);
      if (!bd)
        throw std::runtime_error("NanoVDB data allocation failed");
      bnSetData(sf, "data", bd.get());
      bnSet1i(sf, "filterMode", m_filter == "nearest"
          ? BN_TEXTURE_NEAREST : BN_TEXTURE_LINEAR);
      setBarneyRoi(sf);
      bnCommit(sf);
      m_empty = false;
      m_valid = true;
    }
    catch (const std::exception &e) {
      invalidate(e.what());
    }

    void NanoVDBSpatialField::invalidate(const char *reason)
    {
      m_valid = false;
      m_empty = true;
      cleanup();
      m_bounds.invalidate();
      reportMessage(ANARI_SEVERITY_ERROR, "NanoVDB update failed: %s", reason);
    }

    BNScalarField NanoVDBSpatialField::createBarneyScalarField() const
    {
      int slot = deviceState()->slot;
      auto context = deviceState()->tether->context;

      BNScalarField sf = bnScalarFieldCreate(context, slot, "NanoVDB");
      if (!sf)
        throw std::runtime_error("NanoVDB field allocation failed");
      return sf;
    }

    box3 NanoVDBSpatialField::bounds() const
    {
      return clipToRoi(m_bounds);
    }
  
    bool NanoVDBSpatialField::isValid() const
    {
      return m_valid;
    }
  
    // UnstructuredField //

    UnstructuredField::UnstructuredField(BarneyGlobalState *s)
      : SpatialField(s), m_params(this) {}

    UnstructuredField::~UnstructuredField()
    {
      if (m_bnData.vertices)       bnRelease(m_bnData.vertices);
      if (m_bnData.scalars)        bnRelease(m_bnData.scalars);
      if (m_bnData.indices)        bnRelease(m_bnData.indices);
      if (m_bnData.cellType)       bnRelease(m_bnData.cellType);
      if (m_bnData.elementOffsets) bnRelease(m_bnData.elementOffsets);
    }

    void UnstructuredField::commitParameters()
    {
      Object::commitParameters();

      m_params.vertexPosition = getParamObject<helium::Array1D>("vertex.position");
      m_params.vertexData     = getParamObject<helium::Array1D>("vertex.data");
      m_params.cellData       = getParamObject<helium::Array1D>("cell.data");
      m_params.index          = getParamObject<helium::Array1D>("index");
      m_params.cellType       = getParamObject<helium::Array1D>("cell.type");
      m_params.cellBegin      = getParamObject<helium::Array1D>("cell.begin");
      if (!m_params.cellBegin) // some older apps use "cell.index"
        m_params.cellBegin = getParamObject<helium::Array1D>("cell.index");
      commitRoi();
    }

    void UnstructuredField::finalize()
    {
      if (!m_params.vertexPosition) {
        reportMessage(ANARI_SEVERITY_WARNING,
                      "missing required parameter 'vertex.position' "
                      "on unstructured spatial field");
        return;
      }
      if (m_params.vertexPosition->elementType() != ANARI_FLOAT32_VEC3) {
        reportMessage(ANARI_SEVERITY_WARNING,
                      "'unstructured::vertex.position' must be ANARI_FLOAT32_VEC3 (is %i) ",
                      m_params.vertexPosition->elementType());
        return;
      }

      if (!m_params.vertexData && !m_params.cellData) {
        reportMessage(ANARI_SEVERITY_WARNING,
                      "missing required parameter 'vertex.data' OR"
                      " 'cell.data' on unstructured spatial field");
        return;
      }

      if (m_params.vertexData && m_params.cellData) {
        reportMessage(ANARI_SEVERITY_WARNING,
                      "this ANARI program is setting *both* 'cell.data' "
                      "*and* 'vertex.data' "
                      "on an unstructured spatial field; this is legal "
                      "in terms of the spec, but doesn't "
                      "make much sense in terms of the data; so might "
                      "indicate something is fishy in the application"
                      );
      }

      if (!m_params.index) {
        reportMessage(ANARI_SEVERITY_WARNING,
                      "missing required parameter 'index' on unstructured spatial field");
        return;
      }

      if (!m_params.cellType) {
        reportMessage(ANARI_SEVERITY_WARNING,
                      "missing required parameter 'cell.type' on unstructured spatial field");
        return;
      }

      if (!m_params.cellBegin) {
        reportMessage(ANARI_SEVERITY_WARNING,
                      "missing required parameter 'cell.begin' on unstructured spatial field");
        return;
      }

      m_bounds.invalidate();

      auto *vertexPositions = m_params.vertexPosition->beginAs<math::float3>();
      int numVertices = (int)m_params.vertexPosition->size();
      auto *vertexData =
        m_params.vertexData ? m_params.vertexData->beginAs<float>() : nullptr;
      auto *cellData =
        m_params.cellData ? m_params.cellData->beginAs<float>() : nullptr;

      /* ANARI Spec: Sampled cell values can be specified either
         per-vertex (via vertex.data) or per-cell (via cell.data). If
         both arrays are explicitly set, vertex.data takes precedence */
      if (vertexData) cellData = nullptr;
    
      int numScalars =
        int(cellData ? m_params.cellData->size() : m_params.vertexData->size());

      for (int i = 0; i < numVertices; i++)
        m_bounds.insert(vertexPositions[i]);

      uint32_t *index32{nullptr};
      if (m_params.index->elementType() == ANARI_UINT32)
        index32 = (uint32_t *)m_params.index->beginAs<uint32_t>();
      else if (m_params.index->elementType() == ANARI_UINT64)
        //      index64 = (uint64_t *)m_params.index->beginAs<uint64_t>();
        reportMessage(ANARI_SEVERITY_ERROR,
                      "'unstructured:index' - we only support 32-bit indices");
      else {
        reportMessage(ANARI_SEVERITY_ERROR,
                      "parameter 'index' on unstructured spatial field has wrong element type");
        return;
      }
      if (m_params.cellBegin->elementType() == ANARI_UINT32)
        index32 = (uint32_t *)m_params.index->beginAs<uint32_t>();
      else if (m_params.cellBegin->elementType() == ANARI_UINT64)
        reportMessage(ANARI_SEVERITY_ERROR,
                      "'unstructured:index' - we only support 32-bit indices");
      else {
        reportMessage(ANARI_SEVERITY_ERROR,
                      "parameter 'index' on unstructured spatial field has wrong element type");
        return;
      }

      //=======================================================
      // get (or create) and populate bn field
      //=======================================================

      int slot = deviceState()->slot;
      auto context = deviceState()->tether->context;

      BNScalarField sf = getBarneyScalarField();

      if (!m_bnData.vertices) {
        m_bnData.vertices
          = bnDataCreate(context, slot, BN_FLOAT3, numVertices, vertexPositions);
      } else {
        bnDataSet(m_bnData.vertices, numVertices, vertexPositions);
      }
    
      if (!m_bnData.scalars) {
        m_bnData.scalars
          = bnDataCreate(context, slot, BN_FLOAT, numScalars,
                         vertexData ? vertexData : cellData);
      } else {
        bnDataSet(m_bnData.scalars, numScalars, vertexData ? vertexData : cellData);
      }

      if (!m_bnData.indices) {
        m_bnData.indices = bnDataCreate(context,
                                        slot,
                                        BN_INT,
                                        m_params.index->size(),
                                        (const int *)m_params.index->data());
      } else {
        bnDataSet(m_bnData.indices, m_params.index->size(),
                  (const int *)m_params.index->data());
      }
    
      if (!m_bnData.cellType) {
        m_bnData.cellType = bnDataCreate(context,
                                         slot,
                                         BN_UINT8,
                                         m_params.cellType->size(),
                                         (const int *)m_params.cellType->data());
      } else {
        bnDataSet(m_bnData.cellType, m_params.cellType->size(),
                  (const int *)m_params.cellType->data());
      }

      if (!m_bnData.elementOffsets) {
        m_bnData.elementOffsets = bnDataCreate(context,
                                               slot,
                                               BN_INT,
                                               m_params.cellBegin->size(),
                                               (const int *)m_params.cellBegin->data());
      } else {
        bnDataSet(m_bnData.elementOffsets, m_params.cellBegin->size(),
                  (const int *)m_params.cellBegin->data());
      }

      bnSetData(sf, "vertex.position", m_bnData.vertices);
      if (vertexData) {
        // this will atomatically set cell.data to 0 on barney side
        bnSetData(sf, "vertex.data", m_bnData.scalars);
      } else {
        // this will atomatically set vertex.data to 0 on barney side
        bnSetData(sf, "cell.data", m_bnData.scalars);
      }
      bnSetData(sf, "index", m_bnData.indices);
      bnSetData(sf, "cell.index", m_bnData.elementOffsets);
      bnSetData(sf, "cell.type", m_bnData.cellType);
      setBarneyRoi(sf);
      bnCommit(sf);
    }

    BNScalarField UnstructuredField::createBarneyScalarField() const
    {
      int slot = deviceState()->slot;
      auto context = deviceState()->tether->context;

      BNScalarField sf = bnScalarFieldCreate(context, slot, "unstructured");
      return sf;
    }

    box3 UnstructuredField::bounds() const
    {
      return clipToRoi(m_bounds);
    }

    bool UnstructuredField::isValid() const
    {
      return m_params.vertexPosition && m_params.index && m_params.cellBegin
        && m_params.cellType && (m_params.vertexData || m_params.cellData);
    }

    // BlockStructuredField //

    BlockStructuredField::BlockStructuredField(BarneyGlobalState *s)
      : SpatialField(s), m_params(this)
    {}

    BlockStructuredField::~BlockStructuredField()
    {
      if (m_bnData.scalars)          bnRelease(m_bnData.scalars);
      if (m_bnData.blockOrigins)     bnRelease(m_bnData.blockOrigins);
      if (m_bnData.blockDims)        bnRelease(m_bnData.blockDims);
      if (m_bnData.blockLevels)      bnRelease(m_bnData.blockLevels);
      if (m_bnData.blockOffsets)     bnRelease(m_bnData.blockOffsets);
    }

    void BlockStructuredField::commitParameters()
    {
      Object::commitParameters();
      m_params.blockOrigins = getParamObject<helium::Array1D>("block.origin");
      m_params.blockDims = getParamObject<helium::Array1D>("block.dimensions");
      m_params.blockLevel = getParamObject<helium::Array1D>("block.level");
      m_params.data = getParamObject<helium::Array1D>("data");
      m_params.origin = getParam<helium::float3>("origin", helium::float3(0.f));
      m_params.spacing = getParam<helium::float3>("spacing", helium::float3(1.f));
      commitRoi();
    }

    void BlockStructuredField::finalize()
    {
      if (!m_params.blockDims) {
        reportMessage(ANARI_SEVERITY_WARNING,
                      "missing required parameter 'block.dimensions' on amr spatial field");
        return;
      }
      if (!m_params.blockOrigins) {
        reportMessage(ANARI_SEVERITY_WARNING,
                      "missing required parameter 'block.origins' on amr spatial field");
        return;
      }

      if (!m_params.blockLevel) {
        reportMessage(ANARI_SEVERITY_WARNING,
                      "missing required parameter 'block.level' on amr spatial field");
        return;
      }

      if (!m_params.data) {
        reportMessage(ANARI_SEVERITY_WARNING,
                      "missing required parameter 'data' on amr spatial field");
        return;
      }

      size_t numBlocks   = m_params.blockLevel->totalSize();
      auto *blockOrigins = m_params.blockOrigins->beginAs<math::int3>();
      auto *blockDims    = m_params.blockDims->beginAs<math::int3>();
      auto *blockLevels  = m_params.blockLevel->beginAs<int>();

      m_generatedBlockOffsets.resize(numBlocks);
      
      m_bounds.invalidate();

      size_t nextOffset = 0;
      box3f worldBounds;
      for (size_t i = 0; i < numBlocks; ++i) {
        const int level = *(blockLevels + i);

        vec3i org = (const vec3i&)blockOrigins[i];
        vec3i dims = (const vec3i&)blockDims[i];

        float cellSize = 1.f/(1<<blockLevels[i]);
        const vec3f lower = (const vec3f &)m_params.origin
          + (const vec3f &)m_params.spacing
          * (cellSize*(vec3f(org)-.5f));
        const vec3f upper = (const vec3f &)m_params.origin
          + (const vec3f &)m_params.spacing
          * (cellSize*(vec3f(org+dims)+.5f));
        box3f bb(lower,upper);
        worldBounds.extend(bb);
        
        m_generatedBlockOffsets[i] = nextOffset;
        nextOffset += dims.x*dims.y*dims.z;
      }
      (vec3f&)m_bounds.lower = worldBounds.lower;
      (vec3f&)m_bounds.upper = worldBounds.upper;

      //=======================================================
      // get (or create) and populate bn field
      //=======================================================

      int slot = deviceState()->slot;
      auto context = deviceState()->tether->context;

      BNScalarField sf = getBarneyScalarField();

      size_t numScalars = m_params.data->size();

      if (!m_bnData.scalars) {
        m_bnData.scalars =
          bnDataCreate(context, slot, BN_FLOAT32, numScalars,
                       m_params.data->beginAs<float>());
      } else {
        bnDataSet(m_bnData.scalars, numScalars,
                  m_params.data->beginAs<float>());
      }

      if (!m_bnData.blockOrigins) {
        m_bnData.blockOrigins =
          bnDataCreate(context, slot, BN_INT32_VEC3, numBlocks,
                       blockOrigins);
      } else {
        bnDataSet(m_bnData.blockOrigins, numBlocks,
                  blockOrigins);
      }


      if (!m_bnData.blockDims) {
        m_bnData.blockDims =
          bnDataCreate(context, slot, BN_INT32_VEC3, numBlocks,
                       blockDims);
      } else {
        bnDataSet(m_bnData.blockDims, numBlocks, blockDims);
      }

      if (!m_bnData.blockLevels) {
        m_bnData.blockLevels =
          bnDataCreate(context, slot, BN_INT32, numBlocks, blockLevels);
      } else {
        bnDataSet(m_bnData.blockLevels, numBlocks, blockLevels);
      }
      
      if (!m_bnData.blockOffsets) {
        m_bnData.blockOffsets =
          bnDataCreate(context, slot, BN_UINT64, numBlocks,
                       m_generatedBlockOffsets.data());
      } else {
        bnDataSet(m_bnData.blockOffsets, numBlocks,
                  m_generatedBlockOffsets.data());
      }
      
      bnSetData(sf, "scalars",      m_bnData.scalars);
      bnSetData(sf, "grid.origins", m_bnData.blockOrigins);
      bnSetData(sf, "grid.dims",    m_bnData.blockDims);
      bnSetData(sf, "grid.levels",  m_bnData.blockLevels);
      bnSetData(sf, "grid.offsets", m_bnData.blockOffsets);
      bnSetVec (sf, "gridOrigin",   m_params.origin);
      bnSetVec (sf, "gridSpacing",  m_params.spacing);
      setBarneyRoi(sf);
      bnCommit(sf);
    }

    BNScalarField BlockStructuredField::createBarneyScalarField() const
    {
      int slot = deviceState()->slot;
      auto context = deviceState()->tether->context;

      BNScalarField sf = bnScalarFieldCreate(context, slot, "BlockStructuredAMR");
      return sf;
    }

    box3 BlockStructuredField::bounds() const
    {
      return clipToRoi(m_bounds);
    }

    // CustomSpatialField //

    CustomSpatialField::CustomSpatialField(BarneyGlobalState *s, const std::string &type)
      : SpatialField(s), m_fieldType(type)
    {
    }

    void CustomSpatialField::commitParameters()
    {
      Object::commitParameters();
    }

    void CustomSpatialField::finalize()
    {
      // Set bounds to a reasonable default sphere
      const float radius = 1.0f;
      m_bounds = box3(math::float3(-radius), math::float3(radius));
    
      // Ensure the Barney field is created before applying parameters
      if (!m_bnField) {
        m_bnField = createBarneyScalarField();
        if (!m_bnField) {
          return;
        }
      }
    
      // Apply parameters to the Barney field
      applyParametersToField();
    }

    void CustomSpatialField::markFinalized()
    {
      // Call base class to mark scene as changed
      SpatialField::markFinalized();
    }

    void CustomSpatialField::applyParametersToField()
    {
      if (!m_bnField)
        {
          return;
        }
    
      int slot = deviceState()->slot;
      auto context = deviceState()->tether->context;
    
      // Iterate over all parameters and forward them to Barney
      for (auto it = params_begin(); it != params_end(); ++it) {
        const std::string& paramName = it->first;
        ANARIDataType paramType = it->second.type();
      
        // Handle array parameters
        if (paramType == ANARI_ARRAY3D) {
          auto array = getParamObject<helium::Array3D>(paramName);
          if (!array || !array->data()) {
            continue;
          }
        
          auto dims = array->size();
          auto elemType = array->elementType();
        
          BNDataType barneyType;
          switch (elemType) {
          case ANARI_FLOAT32: barneyType = BN_FLOAT; break;
          case ANARI_INT32: barneyType = BN_INT; break;
          case ANARI_UINT8:
          case ANARI_UFIXED8: barneyType = BN_UFIXED8; break;
          default:
            continue;
          }
        
          BNTextureData td = bnTextureData3DCreate(context, slot, barneyType,
                                                   dims.x, dims.y, dims.z,
                                                   array->data());
          bnSetObject(m_bnField, paramName.c_str(), td);
          bnRelease(td);
        }
        else if (paramType == ANARI_ARRAY2D) {
          auto array = getParamObject<helium::Array2D>(paramName);
          if (!array || !array->data()) {
            continue;
          }
        
          auto dims = array->size();
          auto elemType = array->elementType();
        
          BNDataType barneyType;
          switch (elemType) {
          case ANARI_FLOAT32: barneyType = BN_FLOAT; break;
          case ANARI_INT32: barneyType = BN_INT; break;
          case ANARI_UINT8:
          case ANARI_UFIXED8: barneyType = BN_UFIXED8; break;
          default:
            continue;
          }
        
          BNTextureData td = bnTextureData2DCreate(context, slot, barneyType,
                                                   dims.x, dims.y,
                                                   array->data());
          bnSetObject(m_bnField, paramName.c_str(), td);
          bnRelease(td);
        }
        else if (paramType == ANARI_ARRAY1D) {
          auto array = getParamObject<helium::Array1D>(paramName);
          if (!array || !array->data()) {
            continue;
          }
        
          auto elemType = array->elementType();
          size_t numElements = array->totalSize();
        
          BNDataType barneyType;
          switch (elemType) {
          case ANARI_FLOAT32: barneyType = BN_FLOAT; break;
          case ANARI_INT32: barneyType = BN_INT; break;
          case ANARI_UINT8:
          case ANARI_UFIXED8: barneyType = BN_UFIXED8; break;
          default:
            continue;
          }
        
          BNData data = bnDataCreate(context, slot, barneyType, numElements, array->data());
          bnSetObject(m_bnField, paramName.c_str(), data);
          bnRelease(data);
        }
        // Handle scalar parameters
        else {
          switch (paramType) {
          case ANARI_FLOAT32:
            bnSet1f(m_bnField, paramName.c_str(), getParam<float>(paramName, 0.0f));
            break;
          case ANARI_FLOAT32_VEC2: {
            auto val = getParam<math::float2>(paramName, math::float2(0.0f));
            bnSet2f(m_bnField, paramName.c_str(), val.x, val.y);
            break;
          }
          case ANARI_FLOAT32_VEC3: {
            auto val = getParam<math::float3>(paramName, math::float3(0.0f));
            bnSet3f(m_bnField, paramName.c_str(), val.x, val.y, val.z);
            break;
          }
          case ANARI_INT32:
            bnSet1i(m_bnField, paramName.c_str(), getParam<int>(paramName, 0));
            break;
          case ANARI_UINT32:
            bnSet1i(m_bnField, paramName.c_str(), (int)getParam<uint32_t>(paramName, 0));
            break;
          case ANARI_BOOL:
            bnSet1i(m_bnField, paramName.c_str(), getParam<bool>(paramName, false) ? 1 : 0);
            break;
          default:
            break;
          }
        }
      }
    
      // Commit the field with all parameters
      bnCommit(m_bnField);
    }

    BNScalarField CustomSpatialField::createBarneyScalarField() const
    {
      int slot = deviceState()->slot;
      auto context = deviceState()->tether->context;
    
      // Create a Barney scalar field using the registered type name
      BNScalarField sf = bnScalarFieldCreate(context, slot, m_fieldType.c_str());
    
      if (!sf) {
        reportMessage(ANARI_SEVERITY_WARNING,
                      "Failed to create Barney scalar field of type '%s' - field type not registered?",
                      m_fieldType.c_str());
      } else {
        reportMessage(ANARI_SEVERITY_INFO,
                      "Successfully created Barney scalar field of type '%s'",
                      m_fieldType.c_str());
      }
    
      return sf;
    }

    box3 CustomSpatialField::bounds() const
    {
      return m_bounds;
    }

    bool CustomSpatialField::isValid() const
    {
      return !m_fieldType.empty();
    }

  }
}

BARNEY_ANARI_TYPEFOR_DEFINITION(BARNEY_NS::anari::SpatialField *);
