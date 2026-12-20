// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#pragma once

#include "voxel.h"

#define B3_VOXEL_NEIGHBOR_TOL 0.0175f
#define B3_VOXEL_CLUSTER_DOT 0.996f
#define B3_VOXEL_NORMAL_MATCH_DOT 0.995f
#define B3_VOXEL_INITIAL_CAND_CAP 64
#define B3_VOXEL_MAX_CAND_CAP 4096

#define B3_RECT_EDGE_NEG_U 0x01u
#define B3_RECT_EDGE_POS_U 0x02u
#define B3_RECT_EDGE_NEG_V 0x04u
#define B3_RECT_EDGE_POS_V 0x08u

typedef struct b3VoxelCandManifold
{
	b3Vec3 normal;
	b3Vec3 planeNormal;
	float planeOffset;
	b3AABB rectBounds;
	int pointCount;
	int sliceIndex;
	uint8_t faceCode;
	bool fromHullFace;
	b3LocalManifoldPoint points[B3_MAX_MANIFOLD_POINTS];
} b3VoxelCandManifold;

typedef struct b3VoxelCandList
{
	b3Arena* arena;
	b3VoxelCandManifold* items;
	int count;
	int capacity;
} b3VoxelCandList;

typedef struct b3VoxelClipVtx
{
	b3Vec3 pos;
	b3FeaturePair pair;
} b3VoxelClipVtx;

void b3VoxPushCand( b3VoxelCandList* list, const b3VoxelCandManifold* cand );
uint32_t b3VoxMakeFeatureId( int faceCode, int sliceIndex, b3FeaturePair pair );
void b3GatherVoxelSphereCandidates( b3VoxelCandList* out, const b3VoxelData* data, const b3Sphere* sphereB,
									b3Transform xfBtoA, float specDist );
void b3GatherVoxelCapsuleCandidates( b3VoxelCandList* out, const b3VoxelData* data, const b3Capsule* capB,
									 b3Transform xfBtoA, float specDist );
void b3GatherVoxelHullCandidates( b3VoxelCandList* out, const b3VoxelData* data, const b3HullData* hullB,
								  b3Transform xfBtoA, float specDist, float linearSlop );
