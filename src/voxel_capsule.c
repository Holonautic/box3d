// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "voxel.h"
#include "voxel_internal.h"

#include "contact.h"
#include "ctz.h"
#include "manifold.h"

#include "box3d/constants.h"
#include "box3d/math_functions.h"

#include <math.h>

// Gather candidate sphere-vs-voxel manifolds (cell AABBs + neighbor-masked Voronoi suppression).
void b3GatherVoxelSphereCandidates( b3VoxelCandList* out, const b3VoxelData* data, const b3Sphere* sphereB,
									b3Transform xfBtoA, float specDist )
{
	b3Vec3 center = b3TransformPoint( xfBtoA, sphereB->center );
	float radius = sphereB->radius;
	float maxDist = radius + specDist;
	float maxDistSq = maxDist * maxDist;

	float h = data->cellSize;
	float invH = data->invCellSize;
	int ix0 = b3MaxInt( 0, (int)floorf( ( center.x - maxDist - data->origin.x ) * invH ) );
	int iy0 = b3MaxInt( 0, (int)floorf( ( center.y - maxDist - data->origin.y ) * invH ) );
	int iz0 = b3MaxInt( 0, (int)floorf( ( center.z - maxDist - data->origin.z ) * invH ) );
	int ix1 = b3MinInt( data->cellCountX - 1, (int)floorf( ( center.x + maxDist - data->origin.x ) * invH ) );
	int iy1 = b3MinInt( data->cellCountY - 1, (int)floorf( ( center.y + maxDist - data->origin.y ) * invH ) );
	int iz1 = b3MinInt( data->cellCountZ - 1, (int)floorf( ( center.z + maxDist - data->origin.z ) * invH ) );
	if ( ix0 > ix1 || iy0 > iy1 || iz0 > iz1 )
	{
		return;
	}

	for ( int bz = iz0 >> 3; bz <= iz1 >> 3; ++bz )
	{
		int oz = bz << 3;
		int lz0 = b3MaxInt( 0, iz0 - oz );
		int lz1 = b3MinInt( 7, iz1 - oz );
		for ( int by = iy0 >> 3; by <= iy1 >> 3; ++by )
		{
			int oy = by << 3;
			int ly0 = b3MaxInt( 0, iy0 - oy );
			int ly1 = b3MinInt( 7, iy1 - oy );
			for ( int bx = ix0 >> 3; bx <= ix1 >> 3; ++bx )
			{
				if ( !b3VoxelBitTest( data->surfaceBricks, b3VoxelBrickBitIndex( data, bx, by, bz ) ) )
				{
					continue;
				}
				int ox = bx << 3;
				int lx0 = b3MaxInt( 0, ix0 - ox );
				int lx1 = b3MinInt( 7, ix1 - ox );
				int dIdx = b3VoxelDirIndex( data, bx, by, bz );
				const b3VoxelBrick* cur = data->bricks + data->directory[dIdx];
				const b3VoxelBrick* px = data->bricks + data->directory[dIdx + 1];
				const b3VoxelBrick* nx = data->bricks + data->directory[dIdx - 1];
				const b3VoxelBrick* py = data->bricks + data->directory[dIdx + data->dirStrideY];
				const b3VoxelBrick* ny = data->bricks + data->directory[dIdx - data->dirStrideY];
				const b3VoxelBrick* pz = data->bricks + data->directory[dIdx + data->dirStrideZ];
				const b3VoxelBrick* nz = data->bricks + data->directory[dIdx - data->dirStrideZ];
				bool fullInterior = ( ox + 8 <= data->cellCountX ) && ( oy + 8 <= data->cellCountY ) &&
									( oz + 8 <= data->cellCountZ );

				uint64_t xMask = ( ( 1ULL << ( lx1 - lx0 + 1 ) ) - 1ULL ) << lx0;
				uint64_t winMask = 0ULL;
				for ( int ly = ly0; ly <= ly1; ++ly )
				{
					winMask |= xMask << ( ly << 3 );
				}

				for ( int lz = lz0; lz <= lz1; ++lz )
				{
					uint64_t im = fullInterior ? ~0ULL : b3VoxelInteriorSliceMask( data, bx, by, bz, lz );
					uint64_t faces[6];
					b3VoxelSliceExposedMasks( cur, px, nx, py, ny, pz, nz, lz, im, faces );
					uint64_t surf = ( faces[0] | faces[1] | faces[2] | faces[3] | faces[4] | faces[5] ) & winMask;
					while ( surf != 0ULL )
					{
						int bit = (int)b3CTZ64( surf );
						surf &= surf - 1ULL;
						int gx = ox + ( bit & 7 );
						int gy = oy + ( bit >> 3 );
						int gz = oz + lz;
						b3AABB box = {
							{ data->origin.x + (float)gx * h, data->origin.y + (float)gy * h, data->origin.z + (float)gz * h },
							{ data->origin.x + (float)( gx + 1 ) * h, data->origin.y + (float)( gy + 1 ) * h,
							  data->origin.z + (float)( gz + 1 ) * h },
						};
						b3Vec3 q = b3VoxelClosestPointOnAABB( box, center );
						b3Vec3 delta = b3Sub( center, q );
						float d2 = b3Dot( delta, delta );
						if ( d2 > maxDistSq || d2 <= 1.0e-12f )
						{
							continue;
						}

						int sx = delta.x > 1.0e-6f ? 1 : ( delta.x < -1.0e-6f ? -1 : 0 );
						int sy = delta.y > 1.0e-6f ? 1 : ( delta.y < -1.0e-6f ? -1 : 0 );
						int sz = delta.z > 1.0e-6f ? 1 : ( delta.z < -1.0e-6f ? -1 : 0 );
						int activeAxes = ( sx != 0 ) + ( sy != 0 ) + ( sz != 0 );
						uint64_t bm = 1ULL << bit;
						if ( activeAxes != 1 )
						{
							uint8_t fmask = ( ( faces[0] & bm ) ? B3_VOXEL_MASK_POS_X : 0u ) |
											( ( faces[1] & bm ) ? B3_VOXEL_MASK_NEG_X : 0u ) |
											( ( faces[2] & bm ) ? B3_VOXEL_MASK_POS_Y : 0u ) |
											( ( faces[3] & bm ) ? B3_VOXEL_MASK_NEG_Y : 0u ) |
											( ( faces[4] & bm ) ? B3_VOXEL_MASK_POS_Z : 0u ) |
											( ( faces[5] & bm ) ? B3_VOXEL_MASK_NEG_Z : 0u );
							if ( !b3VoxelVoronoiActive( data, gx, gy, gz, fmask, sx, sy, sz ) )
							{
								continue;
							}
						}
						else
						{
							if ( ( sx > 0 && !( faces[0] & bm ) ) || ( sx < 0 && !( faces[1] & bm ) ) ||
								 ( sy > 0 && !( faces[2] & bm ) ) || ( sy < 0 && !( faces[3] & bm ) ) ||
								 ( sz > 0 && !( faces[4] & bm ) ) || ( sz < 0 && !( faces[5] & bm ) ) )
							{
								continue;
							}
						}

						float dist = sqrtf( d2 );
						b3Vec3 normal = b3MulSV( 1.0f / dist, delta );
						float sep = dist - radius;
						int faceCode = b3_voxelFaceConvexEdge;
						int sliceIdx = 0;
						if ( activeAxes == 1 )
						{
							if ( sx != 0 ) { faceCode = sx > 0 ? b3_voxelFacePosX : b3_voxelFaceNegX; sliceIdx = gx; }
							else if ( sy != 0 ) { faceCode = sy > 0 ? b3_voxelFacePosY : b3_voxelFaceNegY; sliceIdx = gy; }
							else { faceCode = sz > 0 ? b3_voxelFacePosZ : b3_voxelFaceNegZ; sliceIdx = gz; }
						}
						else if ( activeAxes == 3 )
						{
							faceCode = b3_voxelFaceCornerOrInterior;
							sliceIdx = ( gx + gy + gz ) & 0x1FFF;
						}
						else
						{
							sliceIdx = ( ( sx != 0 ? gx : gy ) ^ ( sz != 0 ? gz : gy ) ) & 0x1FFF;
						}

						b3VoxelCandManifold cand = { 0 };
						cand.normal = normal;
						cand.pointCount = 1;
						cand.points[0].point = b3MulAdd( q, 0.5f * sep, normal );
						cand.points[0].separation = sep;
						cand.points[0].pair = b3FeaturePair_single;
						cand.points[0].triangleIndex = b3PackVoxelHit( data, gx, gy, gz, faceCode );
						cand.planeNormal = normal;
						cand.planeOffset = b3Dot( normal, q );
						cand.sliceIndex = sliceIdx;
						cand.faceCode = (uint8_t)faceCode;
						b3VoxPushCand( out, &cand );
					}
				}
			}
		}
	}
}

static inline int b3VoxPackRectHit( const b3VoxelData* data, int wAxis, int uAxis, int vAxis, int w, int u0, int u1,
									int v0, int v1, b3Vec3 p, int faceCode )
{
	float invH = data->invCellSize;
	int c[3];
	c[wAxis] = w;
	c[uAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxis( p, uAxis ) - b3VoxVecAxis( data->origin, uAxis ) ) * invH ), u0, u1 - 1 );
	c[vAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxis( p, vAxis ) - b3VoxVecAxis( data->origin, vAxis ) ) * invH ), v0, v1 - 1 );
	return b3PackVoxelHit( data, c[0], c[1], c[2], faceCode );
}

static inline bool b3VoxSegmentOverlapsRectUV( b3Vec3 c1, b3Vec3 c2, int uAxis, int vAxis, float uMin, float uMax,
											   float vMin, float vMax )
{
	float t0 = 0.0f;
	float t1 = 1.0f;
	const int axes[2] = { uAxis, vAxis };
	const float lo[2] = { uMin, vMin };
	const float hi[2] = { uMax, vMax };
	for ( int k = 0; k < 2; ++k )
	{
		float o = b3VoxVecAxis( c1, axes[k] );
		float d = b3VoxVecAxis( c2, axes[k] ) - o;
		if ( b3AbsFloat( d ) < 1.0e-8f )
		{
			if ( o < lo[k] || o > hi[k] )
			{
				return false;
			}
		}
		else
		{
			float ta = ( lo[k] - o ) / d;
			float tb = ( hi[k] - o ) / d;
			if ( ta > tb ) { float tmp = ta; ta = tb; tb = tmp; }
			t0 = b3MaxFloat( t0, ta );
			t1 = b3MinFloat( t1, tb );
			if ( t0 > t1 )
			{
				return false;
			}
		}
	}
	return true;
}

static inline uint8_t b3VoxRadialEdgeTag( float nu, float nv )
{
	int su = nu > 1.0e-3f ? 2 : ( nu < -1.0e-3f ? 1 : 0 );
	int sv = nv > 1.0e-3f ? 2 : ( nv < -1.0e-3f ? 1 : 0 );
	return (uint8_t)( su * 3 + sv );
}

// Emit continuous 1-2 point face manifold via Liang-Barsky clip of [c1, c2] against [uMin, uMax] x [vMin, vMax].
static void b3EmitCapsuleFaceManifold( b3VoxelCandList* out, const b3VoxelData* data, b3Vec3 c1, b3Vec3 c2,
									   b3Vec3 segVec, float segLen, float radius, b3AABB slab, int dirCode,
									   int wAxis, int wSign, int uAxis, int vAxis, int w, int u0, int u1, int v0,
									   int v1, float wPlane, float uMin, float uMax, float vMin, float vMax,
									   float specDist )
{
	float signedPlane = (float)wSign * wPlane;
	b3Vec3 faceNormal = b3_voxelFaceNormals[dirCode];
	float t0 = 0.0f;
	float t1 = 1.0f;
	int tag0 = 0;
	int tag1 = 1;
	bool clipped = false;

	const int axes[2] = { uAxis, vAxis };
	const float lo[2] = { uMin, vMin };
	const float hi[2] = { uMax, vMax };
	const int loTag[2] = { 2, 4 };
	const int hiTag[2] = { 3, 5 };

	for ( int k = 0; k < 2; ++k )
	{
		float o = b3VoxVecAxis( c1, axes[k] );
		float dv = b3VoxVecAxis( segVec, axes[k] );
		if ( b3AbsFloat( dv ) < 1.0e-8f )
		{
			if ( o < lo[k] || o > hi[k] )
			{
				clipped = true;
				break;
			}
		}
		else
		{
			float ta = ( lo[k] - o ) / dv;
			float tb = ( hi[k] - o ) / dv;
			int tLo = loTag[k];
			int tHi = hiTag[k];
			if ( ta > tb )
			{
				float tmp = ta;
				ta = tb;
				tb = tmp;
				int itmp = tLo;
				tLo = tHi;
				tHi = itmp;
			}
			if ( ta > t0 )
			{
				t0 = ta;
				tag0 = tLo;
			}
			if ( tb < t1 )
			{
				t1 = tb;
				tag1 = tHi;
			}
			if ( t0 > t1 )
			{
				clipped = true;
				break;
			}
		}
	}

	b3VoxelCandManifold cand = { 0 };
	cand.normal = faceNormal;
	cand.planeNormal = faceNormal;
	cand.planeOffset = signedPlane;
	cand.sliceIndex = w & 0x1FFF;
	cand.faceCode = (uint8_t)dirCode;
	cand.rectBounds = slab;

	if ( !clipped && t0 <= t1 )
	{
		float ts[2] = { t0, t1 };
		int tags[2] = { tag0, tag1 };
		int endCount = ( ( t1 - t0 ) * segLen > 1.0e-4f ) ? 2 : 1;
		for ( int k = 0; k < endCount; ++k )
		{
			b3Vec3 sk = b3MulAdd( c1, ts[k], segVec );
			float sepK = ( b3VoxVecAxis( sk, wAxis ) * (float)wSign - signedPlane ) - radius;
			if ( sepK > specDist )
			{
				continue;
			}
			b3Vec3 pRect = sk;
			b3VoxSetVecAxis( &pRect, wAxis, wPlane );
			b3VoxSetVecAxis( &pRect, uAxis, b3ClampFloat( b3VoxVecAxis( sk, uAxis ), uMin, uMax ) );
			b3VoxSetVecAxis( &pRect, vAxis, b3ClampFloat( b3VoxVecAxis( sk, vAxis ), vMin, vMax ) );

			b3LocalManifoldPoint* pt = cand.points + cand.pointCount++;
			pt->point = b3MulAdd( pRect, 0.5f * sepK, faceNormal );
			pt->separation = sepK;
			pt->pair = b3MakeFeaturePair( b3_featureShapeA, tags[k], b3_featureShapeB, k );
			pt->triangleIndex = b3VoxPackRectHit( data, wAxis, uAxis, vAxis, w, u0, u1, v0, v1, pRect, dirCode );
		}
	}
	else
	{
		// Segment barely outside rect border (rounding on tile seam or overhanging cap whose neighbor is solid).
		b3Vec3 segPt, slabPt;
		float dist = b3VoxelSegmentToAABB( c1, c2, slab, &segPt, &slabPt );
		float sep = dist - radius;
		if ( sep <= specDist )
		{
			float du = b3AbsFloat( b3VoxVecAxis( segPt, uAxis ) - b3VoxVecAxis( slabPt, uAxis ) );
			float dv = b3AbsFloat( b3VoxVecAxis( segPt, vAxis ) - b3VoxVecAxis( slabPt, vAxis ) );
			if ( du <= 1.0e-4f && dv <= 1.0e-4f )
			{
				b3Vec3 pRect = slabPt;
				b3VoxSetVecAxis( &pRect, wAxis, wPlane );
				int endIdx = b3DistanceSquared( segPt, c1 ) <= b3DistanceSquared( segPt, c2 ) ? 0 : 1;
				cand.points[0].point = b3MulAdd( pRect, 0.5f * sep, faceNormal );
				cand.points[0].separation = sep;
				cand.points[0].pair = b3MakeFeaturePair( b3_featureShapeA, 6, b3_featureShapeB, endIdx );
				cand.points[0].triangleIndex = b3VoxPackRectHit( data, wAxis, uAxis, vAxis, w, u0, u1, v0, v1, pRect, dirCode );
				cand.pointCount = 1;
			}
		}
	}

	if ( cand.pointCount > 0 )
	{
		b3VoxPushCand( out, &cand );
	}
}

// Emit 1-2 point contact along a convex perimeter edge when capsule lies nearly parallel to it.
static bool b3EmitParallelEdgeManifold( b3VoxelCandList* out, const b3VoxelData* data, b3Vec3 c1,
										b3Vec3 segVec, float segLen, float radius, b3AABB slab, b3Vec3 normal,
										int wAxis, int wSign, int uAxis, int vAxis, int eAxis, int oAxis,
										int w, int u0, int u1, int v0, int v1, float wPlane,
										float eMin, float eMax, float oCoord, float specDist, int edgeTag,
										int faceCode )
{
	float o = b3VoxVecAxis( c1, eAxis );
	float dv = b3VoxVecAxis( segVec, eAxis );
	float t0 = 0.0f;
	float t1 = 1.0f;
	if ( b3AbsFloat( dv ) < 1.0e-8f )
	{
		if ( o < eMin || o > eMax )
		{
			return false;
		}
	}
	else
	{
		float ta = ( eMin - o ) / dv;
		float tb = ( eMax - o ) / dv;
		if ( ta > tb ) { float tmp = ta; ta = tb; tb = tmp; }
		t0 = b3MaxFloat( t0, ta );
		t1 = b3MinFloat( t1, tb );
		if ( t0 > t1 )
		{
			return false;
		}
	}

	b3Vec3 edgeRef = b3Vec3_zero;
	b3VoxSetVecAxis( &edgeRef, wAxis, wPlane );
	b3VoxSetVecAxis( &edgeRef, oAxis, oCoord );

	b3VoxelCandManifold cand = { 0 };
	cand.normal = normal;
	cand.planeNormal = normal;
	cand.sliceIndex = w & 0x1FFF;
	cand.faceCode = (uint8_t)faceCode;
	cand.rectBounds = slab;

	float ts[2] = { t0, t1 };
	int endCount = ( ( t1 - t0 ) * segLen > 1.0e-4f ) ? 2 : 1;
	for ( int k = 0; k < endCount; ++k )
	{
		b3Vec3 sk = b3MulAdd( c1, ts[k], segVec );
		b3Vec3 pEdge = edgeRef;
		b3VoxSetVecAxis( &pEdge, eAxis, b3ClampFloat( b3VoxVecAxis( sk, eAxis ), eMin, eMax ) );
		float sepK = b3Dot( b3Sub( sk, pEdge ), normal ) - radius;
		if ( sepK > specDist )
		{
			continue;
		}
		if ( !b3VoxVerifyPointVoronoi( data, wAxis, wSign, uAxis, vAxis, w, u0, u1, v0, v1, pEdge, normal ) )
		{
			continue;
		}
		b3LocalManifoldPoint* pt = cand.points + cand.pointCount++;
		pt->point = b3MulAdd( pEdge, 0.5f * sepK, normal );
		pt->separation = sepK;
		pt->pair = b3MakeFeaturePair( b3_featureShapeA, edgeTag, b3_featureShapeB, k );
		pt->triangleIndex = b3VoxPackRectHit( data, wAxis, uAxis, vAxis, w, u0, u1, v0, v1, pEdge, faceCode );
	}
	if ( cand.pointCount > 0 )
	{
		cand.planeOffset = b3Dot( normal, cand.points[0].point );
		b3VoxPushCand( out, &cand );
		return true;
	}
	return false;
}

// Analytical capsule-vs-coalesced-slab narrowphase: smooth radial normals outside the slab,
// Voronoi-masked segment-vs-slab SAT when centerline penetrates (zero dead zone), and
// continuous Liang-Barsky 1-2 point face clipping at all tilt angles.
static void b3CollideCapsuleAndRect( b3VoxelCandList* out, const b3VoxelData* data, b3Vec3 c1, b3Vec3 c2,
									 b3Vec3 segVec, float segLen, b3Vec3 segDir, float radius,
									 b3AABB capAABB, bool anySampleSolid, int dirCode, int wAxis, int wSign,
									 int uAxis, int vAxis, int w, int u0, int u1, int v0, int v1, float wPlane,
									 float specDist, float linearSlop )
{
	float h = data->cellSize;
	float invH = data->invCellSize;
	float origU = b3VoxVecAxis( data->origin, uAxis );
	float origV = b3VoxVecAxis( data->origin, vAxis );
	float uMin = origU + (float)u0 * h;
	float uMax = origU + (float)u1 * h;
	float vMin = origV + (float)v0 * h;
	float vMax = origV + (float)v1 * h;
	float wBack = wPlane - (float)wSign * h;

	if ( b3VoxVecAxis( capAABB.upperBound, uAxis ) < uMin - specDist ||
		 b3VoxVecAxis( capAABB.lowerBound, uAxis ) > uMax + specDist ||
		 b3VoxVecAxis( capAABB.upperBound, vAxis ) < vMin - specDist ||
		 b3VoxVecAxis( capAABB.lowerBound, vAxis ) > vMax + specDist )
	{
		return;
	}

	float c1w = (float)wSign * b3VoxVecAxis( c1, wAxis );
	float c2w = (float)wSign * b3VoxVecAxis( c2, wAxis );
	float segMinW = b3MinFloat( c1w, c2w );
	float segMaxW = b3MaxFloat( c1w, c2w );
	float signedPlane = (float)wSign * wPlane;
	float signedBack = (float)wSign * wBack;
	float faceSep = ( segMinW - signedPlane ) - radius;
	if ( faceSep > specDist || segMaxW + radius < signedBack - specDist )
	{
		return;
	}
	if ( !anySampleSolid && segMaxW + radius < signedPlane )
	{
		return;
	}
	// Centerline strictly behind slab back plane: opposite face or deep-burial escape owns it.
	if ( segMaxW < signedBack - 1.0e-5f )
	{
		return;
	}

	int hu0 = 0, hu1 = 0, hv0 = 0, hv1 = 0;
	bool haveRange = false;
	float edgeMargin = specDist + b3MaxFloat( 0.0f, -faceSep );
	uint8_t checkMask = 0u;
	if ( b3VoxVecAxis( capAABB.lowerBound, uAxis ) < uMin + edgeMargin ) checkMask |= B3_RECT_EDGE_NEG_U;
	if ( b3VoxVecAxis( capAABB.upperBound, uAxis ) > uMax - edgeMargin ) checkMask |= B3_RECT_EDGE_POS_U;
	if ( b3VoxVecAxis( capAABB.lowerBound, vAxis ) < vMin + edgeMargin ) checkMask |= B3_RECT_EDGE_NEG_V;
	if ( b3VoxVecAxis( capAABB.upperBound, vAxis ) > vMax - edgeMargin ) checkMask |= B3_RECT_EDGE_POS_V;
	uint8_t edgeMaskPacked = 0u;
	if ( checkMask != 0u )
	{
		hu0 = b3ClampInt( (int)floorf( ( b3VoxVecAxis( capAABB.lowerBound, uAxis ) - specDist - origU ) * invH ), u0, u1 - 1 );
		hu1 = b3ClampInt( (int)floorf( ( b3VoxVecAxis( capAABB.upperBound, uAxis ) + specDist - origU ) * invH ) + 1, u0 + 1, u1 );
		hv0 = b3ClampInt( (int)floorf( ( b3VoxVecAxis( capAABB.lowerBound, vAxis ) - specDist - origV ) * invH ), v0, v1 - 1 );
		hv1 = b3ClampInt( (int)floorf( ( b3VoxVecAxis( capAABB.upperBound, vAxis ) + specDist - origV ) * invH ) + 1, v0 + 1, v1 );
		haveRange = true;
		edgeMaskPacked = b3VoxComputeRectConvexEdges( data, wAxis, wSign, uAxis, vAxis, w, u0, u1, v0, v1, hu0, hu1, hv0, hv1, checkMask );
	}
	uint8_t convexEdgeMask = edgeMaskPacked & 0x0Fu;
	uint8_t allConvexEdgeMask = edgeMaskPacked >> 4;
	const float kTieTol = 0.005f * linearSlop;

	b3AABB slab;
	float* sLo = &slab.lowerBound.x;
	float* sHi = &slab.upperBound.x;
	sLo[uAxis] = uMin;
	sHi[uAxis] = uMax;
	sLo[vAxis] = vMin;
	sHi[vAxis] = vMax;
	if ( wSign > 0 )
	{
		sLo[wAxis] = wBack;
		sHi[wAxis] = wPlane;
	}
	else
	{
		sLo[wAxis] = wPlane;
		sHi[wAxis] = wBack;
	}

	// Flat interior fast path: no convex perimeter edges near capsule.
	if ( convexEdgeMask == 0u )
	{
		float backSep = ( signedBack - segMaxW ) - radius;
		if ( backSep > faceSep + kTieTol )
		{
			if ( !haveRange )
			{
				hu0 = b3ClampInt( (int)floorf( ( b3VoxVecAxis( capAABB.lowerBound, uAxis ) - specDist - origU ) * invH ), u0, u1 - 1 );
				hu1 = b3ClampInt( (int)floorf( ( b3VoxVecAxis( capAABB.upperBound, uAxis ) + specDist - origU ) * invH ) + 1, u0 + 1, u1 );
				hv0 = b3ClampInt( (int)floorf( ( b3VoxVecAxis( capAABB.lowerBound, vAxis ) - specDist - origV ) * invH ), v0, v1 - 1 );
				hv1 = b3ClampInt( (int)floorf( ( b3VoxVecAxis( capAABB.upperBound, vAxis ) + specDist - origV ) * invH ) + 1, v0 + 1, v1 );
			}
			if ( b3VoxRectOppositeExposed( data, wAxis, wSign, uAxis, vAxis, w, hu0, hu1, hv0, hv1 ) )
			{
				return;
			}
		}
		b3EmitCapsuleFaceManifold( out, data, c1, c2, segVec, segLen, radius, slab, dirCode, wAxis, wSign, uAxis, vAxis,
								   w, u0, u1, v0, v1, wPlane, uMin, uMax, vMin, vMax, specDist );
		return;
	}

	// Side-face yield checks on perimeter edges that are uniformly convex across the query window.
	if ( allConvexEdgeMask & B3_RECT_EDGE_NEG_U )
	{
		float s = ( uMin - b3MaxFloat( b3VoxVecAxis( c1, uAxis ), b3VoxVecAxis( c2, uAxis ) ) ) - radius;
		if ( s > faceSep + kTieTol ) return;
	}
	if ( allConvexEdgeMask & B3_RECT_EDGE_POS_U )
	{
		float s = ( b3MinFloat( b3VoxVecAxis( c1, uAxis ), b3VoxVecAxis( c2, uAxis ) ) - uMax ) - radius;
		if ( s > faceSep + kTieTol ) return;
	}
	if ( allConvexEdgeMask & B3_RECT_EDGE_NEG_V )
	{
		float s = ( vMin - b3MaxFloat( b3VoxVecAxis( c1, vAxis ), b3VoxVecAxis( c2, vAxis ) ) ) - radius;
		if ( s > faceSep + kTieTol ) return;
	}
	if ( allConvexEdgeMask & B3_RECT_EDGE_POS_V )
	{
		float s = ( b3MinFloat( b3VoxVecAxis( c1, vAxis ), b3VoxVecAxis( c2, vAxis ) ) - vMax ) - radius;
		if ( s > faceSep + kTieTol ) return;
	}

	b3Vec3 segPt, slabPt;
	float dist = b3VoxelSegmentToAABB( c1, c2, slab, &segPt, &slabPt );

	// Regime I: centerline strictly outside slab (all speculative & shallow penetrations < radius).
	if ( dist > 1.0e-6f )
	{
		float sep = dist - radius;
		if ( sep > specDist )
		{
			return;
		}
		float backSep = ( signedBack - segMaxW ) - radius;
		if ( backSep > sep + kTieTol &&
			 b3VoxRectOppositeExposed( data, wAxis, wSign, uAxis, vAxis, w, hu0, hu1, hv0, hv1 ) )
		{
			return;
		}

		b3Vec3 delta = b3Sub( segPt, slabPt );
		float du = b3VoxVecAxis( delta, uAxis );
		float dv = b3VoxVecAxis( delta, vAxis );
		float dw = b3VoxVecAxis( delta, wAxis ) * (float)wSign;
		if ( b3AbsFloat( du ) <= 1.0e-6f && b3AbsFloat( dv ) <= 1.0e-6f && dw > 0.0f )
		{
			b3EmitCapsuleFaceManifold( out, data, c1, c2, segVec, segLen, radius, slab, dirCode, wAxis, wSign, uAxis, vAxis,
									   w, u0, u1, v0, v1, wPlane, uMin, uMax, vMin, vMax, specDist );
			return;
		}

		b3Vec3 n = b3MulSV( 1.0f / dist, delta );
		if ( !b3VoxInRectVoronoiCone( n, wAxis, wSign, uAxis, vAxis, convexEdgeMask ) ||
			 !b3VoxVerifyPointVoronoi( data, wAxis, wSign, uAxis, vAxis, w, u0, u1, v0, v1, slabPt, n ) )
		{
			if ( b3VoxSegmentOverlapsRectUV( c1, c2, uAxis, vAxis, uMin, uMax, vMin, vMax ) && faceSep <= specDist )
			{
				b3EmitCapsuleFaceManifold( out, data, c1, c2, segVec, segLen, radius, slab, dirCode, wAxis, wSign, uAxis, vAxis,
										   w, u0, u1, v0, v1, wPlane, uMin, uMax, vMin, vMax, specDist );
			}
			return;
		}

		// Canonical axis-dominance ownership so an exposed 90-degree outer edge emits once.
		float nw = b3VoxVecAxis( n, wAxis ) * (float)wSign;
		float absU = b3AbsFloat( b3VoxVecAxis( n, uAxis ) );
		float absV = b3AbsFloat( b3VoxVecAxis( n, vAxis ) );
		bool yieldU = ( absU > nw + 1.0e-5f ) || ( b3AbsFloat( absU - nw ) <= 1.0e-5f && uAxis > wAxis );
		bool yieldV = ( absV > nw + 1.0e-5f ) || ( b3AbsFloat( absV - nw ) <= 1.0e-5f && vAxis > wAxis );
		if ( nw < -1.0e-4f || yieldU || yieldV )
		{
			return;
		}

		int faceCode = ( absU > 1.0e-3f && absV > 1.0e-3f ) ? b3_voxelFaceCornerOrInterior : b3_voxelFaceConvexEdge;
		uint8_t edgeTag = b3VoxRadialEdgeTag( b3VoxVecAxis( n, uAxis ), b3VoxVecAxis( n, vAxis ) );
		if ( faceCode == b3_voxelFaceConvexEdge )
		{
			bool alongU = ( absU <= 1.0e-3f );
			int eAxis = alongU ? uAxis : vAxis;
			int oAxis = alongU ? vAxis : uAxis;
			if ( b3AbsFloat( b3VoxVecAxis( segDir, eAxis ) ) > 0.985f )
			{
				float eMin = alongU ? uMin : vMin;
				float eMax = alongU ? uMax : vMax;
				float oCoord = b3VoxVecAxis( slabPt, oAxis );
				if ( b3EmitParallelEdgeManifold( out, data, c1, segVec, segLen, radius, slab, n, wAxis, wSign,
												 uAxis, vAxis, eAxis, oAxis, w, u0, u1, v0, v1, wPlane, eMin, eMax,
												 oCoord, specDist, edgeTag, faceCode ) )
				{
					return;
				}
			}
		}

		int endIdx = b3DistanceSquared( segPt, c1 ) <= b3DistanceSquared( segPt, c2 ) ? 0 : 1;
		b3VoxelCandManifold cand = { 0 };
		cand.normal = n;
		cand.planeNormal = n;
		cand.planeOffset = b3Dot( n, slabPt );
		cand.sliceIndex = w & 0x1FFF;
		cand.faceCode = (uint8_t)faceCode;
		cand.rectBounds = slab;
		cand.pointCount = 1;
		cand.points[0].point = b3MulAdd( slabPt, 0.5f * sep, n );
		cand.points[0].separation = sep;
		cand.points[0].pair = b3MakeFeaturePair( b3_featureShapeA, edgeTag, b3_featureShapeB, endIdx );
		cand.points[0].triangleIndex = b3VoxPackRectHit( data, wAxis, uAxis, vAxis, w, u0, u1, v0, v1, slabPt, faceCode );
		b3VoxPushCand( out, &cand );
		return;
	}

	// Regime II: centerline intersects slab (depth >= radius) — exact Voronoi-masked SAT, zero dead zone.
	b3Vec3 faceNormal = b3_voxelFaceNormals[dirCode];
	enum { CAP_AXIS_FACE, CAP_AXIS_EDGE } bestKind = CAP_AXIS_FACE;
	float bestSep = faceSep;
	b3Vec3 bestNormal = faceNormal;
	int bestEdgeA = -1;
	bool yieldToOtherFace = false;

	int activeEdgeDirs = 0;
	if ( convexEdgeMask & ( B3_RECT_EDGE_NEG_V | B3_RECT_EDGE_POS_V ) ) activeEdgeDirs |= 1; // U edges
	if ( convexEdgeMask & ( B3_RECT_EDGE_NEG_U | B3_RECT_EDGE_POS_U ) ) activeEdgeDirs |= 2; // V edges

	for ( int ea = 0; ea < 2; ++ea )
	{
		if ( ( activeEdgeDirs & ( 1 << ea ) ) == 0 )
		{
			continue;
		}
		int oAxis = ( ea == 0 ) ? vAxis : uAxis;
		float bw = b3VoxVecAxis( segVec, wAxis );
		float bo = b3VoxVecAxis( segVec, oAxis );
		float cLenSq = bw * bw + bo * bo;
		if ( cLenSq < 1.0e-6f )
		{
			continue;
		}
		float invLen = 1.0f / sqrtf( cLenSq );
		float nw = bo * invLen;
		float no = -bw * invLen;
		if ( nw * (float)wSign < 0.0f )
		{
			nw = -nw;
			no = -no;
		}
		b3Vec3 n = b3Vec3_zero;
		b3VoxSetVecAxis( &n, wAxis, nw );
		b3VoxSetVecAxis( &n, oAxis, no );
		if ( !b3VoxInRectVoronoiCone( n, wAxis, wSign, uAxis, vAxis, convexEdgeMask ) )
		{
			continue;
		}

		float slabMax = ( nw >= 0.0f ? sHi[wAxis] : sLo[wAxis] ) * nw +
						( no >= 0.0f ? sHi[oAxis] : sLo[oAxis] ) * no;
		float p1 = nw * b3VoxVecAxis( c1, wAxis ) + no * b3VoxVecAxis( c1, oAxis );
		float p2 = nw * b3VoxVecAxis( c2, wAxis ) + no * b3VoxVecAxis( c2, oAxis );
		float sep = ( b3MinFloat( p1, p2 ) - slabMax ) - radius;
		if ( sep > specDist )
		{
			return;
		}
		if ( sep > bestSep + 0.02f * linearSlop )
		{
			bestSep = sep;
			bestNormal = n;
			bestKind = CAP_AXIS_EDGE;
			bestEdgeA = ea;
			float absNw = nw * (float)wSign;
			float absNo = b3AbsFloat( no );
			yieldToOtherFace = ( absNw < 1.0e-3f ) || ( absNo > absNw + 1.0e-5f ) ||
							   ( b3AbsFloat( absNo - absNw ) <= 1.0e-5f && oAxis > wAxis );
		}
	}

	if ( !yieldToOtherFace )
	{
		float backSep = ( signedBack - segMaxW ) - radius;
		if ( backSep > bestSep + kTieTol &&
			 b3VoxRectOppositeExposed( data, wAxis, wSign, uAxis, vAxis, w, hu0, hu1, hv0, hv1 ) )
		{
			return;
		}
	}
	if ( yieldToOtherFace )
	{
		return;
	}

	if ( bestKind == CAP_AXIS_EDGE && bestEdgeA >= 0 )
	{
		b3Vec3 a0 = b3Vec3_zero, a1 = b3Vec3_zero;
		b3VoxSetVecAxis( &a0, wAxis, wPlane );
		b3VoxSetVecAxis( &a1, wAxis, wPlane );
		int eAxis, oAxis;
		float eMin, eMax, oCoord;
		int edgeTag;
		if ( bestEdgeA == 0 )
		{
			eAxis = uAxis;
			oAxis = vAxis;
			eMin = uMin;
			eMax = uMax;
			bool posSide = b3VoxVecAxis( bestNormal, vAxis ) >= 0.0f;
			oCoord = posSide ? vMax : vMin;
			edgeTag = posSide ? 5 : 4;
		}
		else
		{
			eAxis = vAxis;
			oAxis = uAxis;
			eMin = vMin;
			eMax = vMax;
			bool posSide = b3VoxVecAxis( bestNormal, uAxis ) >= 0.0f;
			oCoord = posSide ? uMax : uMin;
			edgeTag = posSide ? 3 : 2;
		}
		b3VoxSetVecAxis( &a0, eAxis, eMin );
		b3VoxSetVecAxis( &a0, oAxis, oCoord );
		b3VoxSetVecAxis( &a1, eAxis, eMax );
		b3VoxSetVecAxis( &a1, oAxis, oCoord );

		if ( b3AbsFloat( b3VoxVecAxis( segDir, eAxis ) ) > 0.985f )
		{
			if ( b3EmitParallelEdgeManifold( out, data, c1, segVec, segLen, radius, slab, bestNormal, wAxis, wSign,
											 uAxis, vAxis, eAxis, oAxis, w, u0, u1, v0, v1, wPlane, eMin, eMax, oCoord,
											 specDist, edgeTag, b3_voxelFaceConvexEdge ) )
			{
				return;
			}
		}

		b3Vec3 pA, pB;
		if ( b3VoxClosestEdgePair( a0, a1, c1, c2, &pA, &pB ) &&
			 b3VoxVerifyPointVoronoi( data, wAxis, wSign, uAxis, vAxis, w, u0, u1, v0, v1, pA, bestNormal ) )
		{
			float sep = b3Dot( b3Sub( pB, pA ), bestNormal ) - radius;
			int endIdx = b3DistanceSquared( pB, c1 ) <= b3DistanceSquared( pB, c2 ) ? 0 : 1;
			b3VoxelCandManifold cand = { 0 };
			cand.normal = bestNormal;
			cand.planeNormal = bestNormal;
			cand.planeOffset = b3Dot( bestNormal, pA );
			cand.sliceIndex = w & 0x1FFF;
			cand.faceCode = (uint8_t)b3_voxelFaceConvexEdge;
			cand.rectBounds = slab;
			cand.pointCount = 1;
			cand.points[0].point = b3MulAdd( pA, 0.5f * sep, bestNormal );
			cand.points[0].separation = sep;
			cand.points[0].pair = b3MakeFeaturePair( b3_featureShapeA, edgeTag, b3_featureShapeB, endIdx );
			cand.points[0].triangleIndex = b3VoxPackRectHit( data, wAxis, uAxis, vAxis, w, u0, u1, v0, v1, pA, b3_voxelFaceConvexEdge );
			b3VoxPushCand( out, &cand );
			return;
		}
	}

	b3EmitCapsuleFaceManifold( out, data, c1, c2, segVec, segLen, radius, slab, dirCode, wAxis, wSign, uAxis, vAxis,
							   w, u0, u1, v0, v1, wPlane, uMin, uMax, vMin, vMax, specDist );
}

// Gather candidate capsule-vs-voxel manifolds via coalesced 32x32 2D face rectangles.
void b3GatherVoxelCapsuleCandidates( b3VoxelCandList* out, const b3VoxelData* data, const b3Capsule* capB,
									 b3Transform xfBtoA, float specDist, float linearSlop )
{
	b3Vec3 c1 = b3TransformPoint( xfBtoA, capB->center1 );
	b3Vec3 c2 = b3TransformPoint( xfBtoA, capB->center2 );
	float radius = capB->radius;
	b3Vec3 segVec = b3Sub( c2, c1 );
	float segLen = b3Length( segVec );
	if ( segLen <= 1.0e-5f )
	{
		b3Sphere sp = { b3Lerp( capB->center1, capB->center2, 0.5f ), radius };
		b3GatherVoxelSphereCandidates( out, data, &sp, xfBtoA, specDist );
		return;
	}
	b3Vec3 segDir = b3MulSV( 1.0f / segLen, segVec );

	b3Vec3 rVec = { radius, radius, radius };
	b3AABB capAABB = { b3Sub( b3Min( c1, c2 ), rVec ), b3Add( b3Max( c1, c2 ), rVec ) };
	b3AABB qBox = b3AABB_Inflate( capAABB, specDist );
	if ( !b3AABB_Overlaps( qBox, data->tightLocalAABB ) )
	{
		return;
	}

	float h = data->cellSize;
	float invH = data->invCellSize;
	int lo[3] = {
		b3MaxInt( 0, (int)floorf( ( qBox.lowerBound.x - data->origin.x ) * invH ) ),
		b3MaxInt( 0, (int)floorf( ( qBox.lowerBound.y - data->origin.y ) * invH ) ),
		b3MaxInt( 0, (int)floorf( ( qBox.lowerBound.z - data->origin.z ) * invH ) ),
	};
	int hi[3] = {
		b3MinInt( data->cellCountX - 1, (int)floorf( ( qBox.upperBound.x - data->origin.x ) * invH ) ),
		b3MinInt( data->cellCountY - 1, (int)floorf( ( qBox.upperBound.y - data->origin.y ) * invH ) ),
		b3MinInt( data->cellCountZ - 1, (int)floorf( ( qBox.upperBound.z - data->origin.z ) * invH ) ),
	};
	if ( lo[0] > hi[0] || lo[1] > hi[1] || lo[2] > hi[2] )
	{
		return;
	}

	uint64_t activeSlices[6];
	if ( !b3VoxelActiveFaceSlices( data, lo, hi, activeSlices ) )
	{
		return;
	}

	b3Vec3 mid = b3Lerp( c1, c2, 0.5f );
	bool anySampleSolid =
		b3VoxelGetCellHalo( data, (int)floorf( ( c1.x - data->origin.x ) * invH ),
							(int)floorf( ( c1.y - data->origin.y ) * invH ),
							(int)floorf( ( c1.z - data->origin.z ) * invH ) ) ||
		b3VoxelGetCellHalo( data, (int)floorf( ( mid.x - data->origin.x ) * invH ),
							(int)floorf( ( mid.y - data->origin.y ) * invH ),
							(int)floorf( ( mid.z - data->origin.z ) * invH ) ) ||
		b3VoxelGetCellHalo( data, (int)floorf( ( c2.x - data->origin.x ) * invH ),
							(int)floorf( ( c2.y - data->origin.y ) * invH ),
							(int)floorf( ( c2.z - data->origin.z ) * invH ) );

	for ( int d = 0; d < 6; ++d )
	{
		uint64_t wBits = activeSlices[d];
		if ( wBits == 0ULL )
		{
			continue;
		}
		int wAxis = d >> 1;
		int wSign = ( ( d & 1 ) == 0 ) ? 1 : -1;
		int uAxis = ( wAxis == 0 ) ? 1 : 0;
		int vAxis = ( wAxis == 2 ) ? 1 : 2;
		int w0 = lo[wAxis], w1 = hi[wAxis];
		int u0All = lo[uAxis], u1All = hi[uAxis];
		int v0All = lo[vAxis], v1All = hi[vAxis];
		bool useBits = ( w1 - w0 ) < 64;

		float c1w = (float)wSign * b3VoxVecAxis( c1, wAxis );
		float c2w = (float)wSign * b3VoxVecAxis( c2, wAxis );
		float segMinW = b3MinFloat( c1w, c2w );
		float segMaxW = b3MaxFloat( c1w, c2w );

		for ( int w = w0; w <= w1; ++w )
		{
			if ( useBits )
			{
				if ( wBits == 0ULL ) break;
				int bit = (int)b3CTZ64( wBits );
				wBits &= wBits - 1ULL;
				w = w0 + bit;
				if ( w > w1 ) break;
			}
			float wPlane = b3VoxVecAxis( data->origin, wAxis ) + (float)( w + ( wSign > 0 ? 1 : 0 ) ) * h;
			float signedPlane = (float)wSign * wPlane;
			float signedBack = signedPlane - h;
			if ( ( segMinW - signedPlane ) - radius > specDist || segMaxW + radius < signedBack - specDist )
			{
				continue;
			}
			if ( !anySampleSolid && segMaxW + radius < signedPlane )
			{
				continue;
			}
			if ( segMaxW < signedBack - 1.0e-5f )
			{
				continue;
			}

			for ( int vTile = v0All; vTile <= v1All; vTile += 32 )
			{
				int vEnd = b3MinInt( v1All, vTile + 31 );
				int vLen = vEnd - vTile + 1;
				for ( int uTile = u0All; uTile <= u1All; uTile += 32 )
				{
					int uEnd = b3MinInt( u1All, uTile + 31 );
					int uLen = uEnd - uTile + 1;
					uint32_t mask[32];
					if ( !b3VoxelFillFaceTileMask( data, wAxis, wSign, uAxis, vAxis, w, uTile, uLen, vTile, vLen, mask ) )
					{
						continue;
					}

					for ( int dv = 0; dv < vLen; ++dv )
					{
						while ( mask[dv] != 0u )
						{
							int du0 = (int)b3CTZ32( mask[dv] );
							uint32_t shifted = mask[dv] >> du0;
							int runLen = ( shifted == 0xFFFFFFFFu ) ? ( 32 - du0 ) : (int)b3CTZ32( ~shifted );
							uint32_t runMask = ( runLen == 32 ) ? 0xFFFFFFFFu : ( ( ( 1u << runLen ) - 1u ) << du0 );
							int dv1 = dv + 1;
							while ( dv1 < vLen && ( mask[dv1] & runMask ) == runMask )
							{
								mask[dv1] &= ~runMask;
								++dv1;
							}
							mask[dv] &= ~runMask;

							b3CollideCapsuleAndRect( out, data, c1, c2, segVec, segLen, segDir, radius, capAABB,
													 anySampleSolid, d, wAxis, wSign, uAxis, vAxis, w, uTile + du0,
													 uTile + du0 + runLen, vTile + dv, vTile + dv1, wPlane, specDist,
													 linearSlop );
						}
					}
				}
			}
		}
	}
}
