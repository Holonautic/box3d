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

static inline float b3VoxVecAxis( b3Vec3 v, int axis )
{
	return axis == 0 ? v.x : ( axis == 1 ? v.y : v.z );
}

static inline void b3VoxSetVecAxis( b3Vec3* v, int axis, float val )
{
	if ( axis == 0 ) v->x = val;
	else if ( axis == 1 ) v->y = val;
	else v->z = val;
}

static inline bool b3VoxInRectVoronoiCone( b3Vec3 n, int wAxis, int wSign, int uAxis, int vAxis, uint8_t convexEdgeMask )
{
	if ( b3VoxVecAxis( n, wAxis ) * (float)wSign < -1.0e-4f )
	{
		return false;
	}
	float nu = b3VoxVecAxis( n, uAxis );
	float nv = b3VoxVecAxis( n, vAxis );
	if ( nu < -1.0e-4f && ( convexEdgeMask & B3_RECT_EDGE_NEG_U ) == 0u )
	{
		return false;
	}
	if ( nu > 1.0e-4f && ( convexEdgeMask & B3_RECT_EDGE_POS_U ) == 0u )
	{
		return false;
	}
	if ( nv < -1.0e-4f && ( convexEdgeMask & B3_RECT_EDGE_NEG_V ) == 0u )
	{
		return false;
	}
	if ( nv > 1.0e-4f && ( convexEdgeMask & B3_RECT_EDGE_POS_V ) == 0u )
	{
		return false;
	}
	return true;
}

static inline bool b3VoxVerifyPointVoronoi( const b3VoxelData* data, int wAxis, int wSign, int uAxis, int vAxis,
											int w, int u0, int u1, int v0, int v1, b3Vec3 pt, b3Vec3 n )
{
	float invH = data->invCellSize;
	int hit[3];
	hit[wAxis] = w;
	hit[uAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxis( pt, uAxis ) - b3VoxVecAxis( data->origin, uAxis ) ) * invH ), u0, u1 - 1 );
	hit[vAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxis( pt, vAxis ) - b3VoxVecAxis( data->origin, vAxis ) ) * invH ), v0, v1 - 1 );

	int s[3] = { 0, 0, 0 };
	s[wAxis] = wSign;
	float nu = b3VoxVecAxis( n, uAxis );
	float nv = b3VoxVecAxis( n, vAxis );
	if ( nu > 1.0e-3f ) s[uAxis] = 1;
	else if ( nu < -1.0e-3f ) s[uAxis] = -1;
	if ( nv > 1.0e-3f ) s[vAxis] = 1;
	else if ( nv < -1.0e-3f ) s[vAxis] = -1;

	uint8_t fmask = b3VoxelCellExposedMaskFast( data, hit[0], hit[1], hit[2] );
	return b3VoxelVoronoiActive( data, hit[0], hit[1], hit[2], fmask, s[0], s[1], s[2] );
}

void b3VoxPushCand( b3VoxelCandList* list, const b3VoxelCandManifold* cand );
uint32_t b3VoxMakeFeatureId( int faceCode, int sliceIndex, b3FeaturePair pair );
int b3VoxClipPolySlab( b3VoxelClipVtx* out, const b3VoxelClipVtx* in, int count, int axis, float sign, float bound,
					   int edgeTag );
int b3VoxClipPolyPlane( b3VoxelClipVtx* out, const b3VoxelClipVtx* in, int count, b3Plane plane, int edgeTag );
bool b3VoxClosestEdgePair( b3Vec3 p1, b3Vec3 q1, b3Vec3 p2, b3Vec3 q2, b3Vec3* outA, b3Vec3* outB );
uint8_t b3VoxComputeRectConvexEdges( const b3VoxelData* data, int wAxis, int wSign, int uAxis, int vAxis,
									 int w, int u0, int u1, int v0, int v1, int hu0, int hu1, int hv0, int hv1,
									 uint8_t checkMask );
bool b3VoxRectOppositeExposed( const b3VoxelData* data, int wAxis, int wSign, int uAxis, int vAxis,
							   int w, int hu0, int hu1, int hv0, int hv1 );
bool b3IsOrthogonalBoxHull( const b3HullData* hullB, b3Vec3* outCenter, b3Vec3* outHalf, b3Matrix3* outRot );
void b3GatherVoxelBoxCandidates( b3VoxelCandList* out, const b3VoxelData* data, b3Vec3 centerInA, b3Matrix3 rot,
								 b3Vec3 half, float specDist, float linearSlop );
void b3GatherVoxelSphereCandidates( b3VoxelCandList* out, const b3VoxelData* data, const b3Sphere* sphereB,
									b3Transform xfBtoA, float specDist );
void b3GatherVoxelCapsuleCandidates( b3VoxelCandList* out, const b3VoxelData* data, const b3Capsule* capB,
									 b3Transform xfBtoA, float specDist, float linearSlop );
void b3GatherVoxelHullCandidatesGeneral( b3VoxelCandList* out, const b3VoxelData* data, const b3HullData* hullB,
										 b3Transform xfBtoA, float specDist, float linearSlop );
void b3GatherVoxelHullCandidates( b3VoxelCandList* out, const b3VoxelData* data, const b3HullData* hullB,
								  b3Transform xfBtoA, float specDist, float linearSlop );

// Precomputed origin-shifted motion state for zero-overhead repeated bilateral nonlinear
// casts against multiple coalesced voxel quads.
typedef struct b3NonlinearPrecomp
{
	b3Vec3 origin;
	b3NonlinearMotion mA;
	b3NonlinearMotion mB;
	float omegaA;
	float omegaB;
	float omegaSum;
	float rPerpA;
	float rPerpB;
	b3Vec3 cA0;
	b3Vec3 cB0;
	b3Transform xfA0;
	b3Transform xfB0;
	b3Vec3 meanB;
} b3NonlinearPrecomp;

void b3InitNonlinearPrecomp( b3NonlinearPrecomp* p, const b3NonlinearMotion* motionA, const b3ShapeProxy* proxyB,
							 const b3NonlinearMotion* motionB );
b3NonlinearCastOutput b3ShapeCastNonlinearQuadPrecomp( const b3NonlinearPrecomp* p, const b3Vec3 quad[4],
													  const b3ShapeProxy* proxyB, float maxFraction,
													  float targetDistance, bool stopAtPenetration,
													  b3Vec3 hintNormalA );
