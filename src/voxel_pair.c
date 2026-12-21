// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "voxel.h"
#include "voxel_internal.h"

#include "contact.h"
#include "ctz.h"
#include "manifold.h"
#include "physics_world.h"
#include "shape.h"

#include "box3d/constants.h"
#include "box3d/math_functions.h"

#include <float.h>
#include <math.h>
#include <string.h>

// Gather voxel-vs-voxel candidate manifolds via asymmetric surface-brick pruning + greedy sub-box merge.
static void b3GatherVoxelPairCandidates( b3VoxelCandList* out, const b3VoxelData* dataA, const b3VoxelData* dataB,
										 b3Transform xfBtoA, float specDist, float linearSlop )
{
	if ( dataA->solidCellCount <= 0 || dataB->solidCellCount <= 0 )
	{
		return;
	}

	b3Transform xfAtoB = b3InvertTransform( xfBtoA );
	b3AABB boundsAInB = b3AABB_Transform( xfAtoB, dataA->tightLocalAABB );
	b3Vec3 sVec = { specDist, specDist, specDist };
	boundsAInB.lowerBound = b3Sub( boundsAInB.lowerBound, sVec );
	boundsAInB.upperBound = b3Add( boundsAInB.upperBound, sVec );
	if ( !b3AABB_Overlaps( boundsAInB, dataB->tightLocalAABB ) )
	{
		return;
	}

	float hB = dataB->cellSize;
	float invHB = dataB->invCellSize;
	b3Matrix3 rotBtoA = b3MakeMatrixFromQuat( xfBtoA.q );

	int bx0 = b3MaxInt( 0, b3VoxelFloorDiv8( (int)floorf( ( boundsAInB.lowerBound.x - dataB->origin.x ) * invHB ) ) );
	int by0 = b3MaxInt( 0, b3VoxelFloorDiv8( (int)floorf( ( boundsAInB.lowerBound.y - dataB->origin.y ) * invHB ) ) );
	int bz0 = b3MaxInt( 0, b3VoxelFloorDiv8( (int)floorf( ( boundsAInB.lowerBound.z - dataB->origin.z ) * invHB ) ) );
	int bx1 = b3MinInt( dataB->brickCountX - 1, b3VoxelFloorDiv8( (int)floorf( ( boundsAInB.upperBound.x - dataB->origin.x ) * invHB ) ) );
	int by1 = b3MinInt( dataB->brickCountY - 1, b3VoxelFloorDiv8( (int)floorf( ( boundsAInB.upperBound.y - dataB->origin.y ) * invHB ) ) );
	int bz1 = b3MinInt( dataB->brickCountZ - 1, b3VoxelFloorDiv8( (int)floorf( ( boundsAInB.upperBound.z - dataB->origin.z ) * invHB ) ) );

	for ( int bz = bz0; bz <= bz1; ++bz )
	{
		int oz = bz << 3;
		for ( int by = by0; by <= by1; ++by )
		{
			int oy = by << 3;
			for ( int bx = bx0; bx <= bx1; ++bx )
			{
				if ( !b3VoxelBitTest( dataB->surfaceBricks, b3VoxelBrickBitIndex( dataB, bx, by, bz ) ) )
				{
					continue;
				}
				int ox = bx << 3;

				// Copy brick occupancy words masked to interior cells and tight-bound occupied cells before transforming into A.
				int dIdx = b3VoxelDirIndex( dataB, bx, by, bz );
				const b3VoxelBrick* b = dataB->bricks + dataB->directory[dIdx];
				uint64_t words[8];
				uint64_t occXY = 0ULL;
				int lzMin = 8, lzMax = -1;
				for ( int lz = 0; lz < 8; ++lz )
				{
					uint64_t w = b->words[lz] & b3VoxelInteriorSliceMask( dataB, bx, by, bz, lz );
					words[lz] = w;
					if ( w != 0ULL )
					{
						occXY |= w;
						if ( lz < lzMin ) lzMin = lz;
						lzMax = lz;
					}
				}
				if ( occXY == 0ULL )
				{
					continue;
				}
				int lyMin = (int)b3CTZ64( occXY ) >> 3;
				int lyMax = ( 63 - b3VoxelCLZ64( occXY ) ) >> 3;
				uint64_t fx = occXY;
				fx |= fx >> 32;
				fx |= fx >> 16;
				fx |= fx >> 8;
				uint32_t xBits = (uint32_t)( fx & 0xFFULL );
				int lxMin = (int)b3CTZ32( xBits );
				int lxMax = 31 - (int)b3CLZ32( xBits );

				b3AABB brickBoxB = {
					{ dataB->origin.x + (float)( ox + lxMin ) * hB, dataB->origin.y + (float)( oy + lyMin ) * hB,
					  dataB->origin.z + (float)( oz + lzMin ) * hB },
					{ dataB->origin.x + (float)( ox + lxMax + 1 ) * hB, dataB->origin.y + (float)( oy + lyMax + 1 ) * hB,
					  dataB->origin.z + (float)( oz + lzMax + 1 ) * hB },
				};
				b3AABB brickInA = b3AABB_Transform( xfBtoA, brickBoxB );
				brickInA.lowerBound = b3Sub( brickInA.lowerBound, sVec );
				brickInA.upperBound = b3Add( brickInA.upperBound, sVec );
				if ( dataA->surfaceBrickCount == 0 || !b3VoxelHasSurfaceInBox( dataA, brickInA ) )
				{
					continue;
				}

				for ( int lz = lzMin; lz <= lzMax; ++lz )
				{
					while ( words[lz] != 0ULL )
					{
						int bit = (int)b3CTZ64( words[lz] );
						int lx0 = bit & 7;
						int ly0 = bit >> 3;
						int rowShift = ly0 << 3;
						uint32_t row = (uint32_t)( ( words[lz] >> ( rowShift + lx0 ) ) & 0xFFULL );
						int xLen = ( row == 0xFFu ) ? ( 8 - lx0 ) : (int)b3CTZ32( ~row );
						uint8_t xMask = (uint8_t)( ( ( 1u << xLen ) - 1u ) << lx0 );

						int ly1 = ly0 + 1;
						while ( ly1 < 8 && ( (uint8_t)( ( words[lz] >> ( ly1 << 3 ) ) & 0xFFULL ) & xMask ) == xMask )
						{
							++ly1;
						}

						uint64_t yxMask = 0ULL;
						for ( int y = ly0; y < ly1; ++y )
						{
							yxMask |= (uint64_t)xMask << ( y << 3 );
						}

						int lz1 = lz + 1;
						while ( lz1 <= lzMax && ( words[lz1] & yxMask ) == yxMask )
						{
							++lz1;
						}

						for ( int z = lz; z < lz1; ++z )
						{
							words[z] &= ~yxMask;
						}

						b3Vec3 bLo = { dataB->origin.x + (float)( ox + lx0 ) * hB,
									   dataB->origin.y + (float)( oy + ly0 ) * hB,
									   dataB->origin.z + (float)( oz + lz ) * hB };
						b3Vec3 bHi = { dataB->origin.x + (float)( ox + lx0 + xLen ) * hB,
									   dataB->origin.y + (float)( oy + ly1 ) * hB,
									   dataB->origin.z + (float)( oz + lz1 ) * hB };
						b3Vec3 half = b3MulSV( 0.5f, b3Sub( bHi, bLo ) );
						b3Vec3 center = b3MulSV( 0.5f, b3Add( bLo, bHi ) );
						b3GatherVoxelBoxCandidates( out, dataA, b3TransformPoint( xfBtoA, center ), rotBtoA, half,
													 specDist, linearSlop );
					}
				}
			}
		}
	}
}

// Apply #212 resting-hull-face sub-plane cull, plane-aware clustering, #227 8-octant culling, and b3ReduceCluster.
static int b3FinalizeVoxelClusters( b3Manifold* outManifolds, int maxManifolds, b3VoxelCandList* cands,
									const b3HullData* hullB, b3Transform xfBtoA, float linearSlop, b3Arena* arena )
{
	int count = cands->count;
	if ( count == 0 || maxManifolds <= 0 )
	{
		return 0;
	}

	b3VoxelCandManifold* items = cands->items;

	// Fast path for the common single-candidate contact (skips #212 and clustering allocations).
	if ( count == 1 )
	{
		const b3VoxelCandManifold* cm = items;
		if ( cm->pointCount <= 0 )
		{
			return 0;
		}
		b3Manifold* dst = outManifolds;
		*dst = (b3Manifold){ 0 };
		dst->normal = cm->normal;
		dst->pointCount = cm->pointCount;
		for ( int k = 0; k < cm->pointCount; ++k )
		{
			const b3LocalManifoldPoint* src = cm->points + k;
			b3ManifoldPoint* mp = dst->points + k;
			mp->anchorA = src->point;
			mp->anchorB = src->point;
			mp->separation = src->separation;
			mp->featureId = b3VoxMakeFeatureId( (int)cm->faceCode, cm->sliceIndex, src->pair );
			mp->triangleIndex = src->triangleIndex;
		}
		return 1;
	}

	// #212 resting-hull-face sub-plane cull.
	if ( hullB != NULL )
	{
		float cosSqTol = 1.0f - B3_VOXEL_NEIGHBOR_TOL * B3_VOXEL_NEIGHBOR_TOL;
		const b3VoxelCandManifold* resting = NULL;
		float bestRestSep = FLT_MAX;
		int bestRestPts = 0;
		for ( int i = 0; i < count; ++i )
		{
			const b3VoxelCandManifold* cm = items + i;
			if ( cm->pointCount > 0 && cm->faceCode < 6 )
			{
				float c = b3Dot( cm->normal, cm->planeNormal );
				if ( c > 0.0f && c * c >= cosSqTol )
				{
					float mSep = FLT_MAX;
					for ( int k = 0; k < cm->pointCount; ++k )
					{
						if ( cm->points[k].separation < mSep )
						{
							mSep = cm->points[k].separation;
						}
					}
					if ( mSep <= linearSlop &&
						 ( resting == NULL || cm->pointCount > bestRestPts ||
						   ( cm->pointCount == bestRestPts && mSep < bestRestSep ) ) )
					{
						resting = cm;
						bestRestSep = mSep;
						bestRestPts = cm->pointCount;
					}
				}
			}
		}
		if ( resting != NULL )
		{
			b3Vec3 n = resting->planeNormal;
			const b3Vec3* localPts = b3GetHullPoints( hullB );
			float hullBottom = FLT_MAX;
			for ( int i = 0; i < hullB->vertexCount; ++i )
			{
				float p = b3Dot( n, b3TransformPoint( xfBtoA, localPts[i] ) );
				if ( p < hullBottom )
				{
					hullBottom = p;
				}
			}
			float restSep = FLT_MAX;
			for ( int i = 0; i < resting->pointCount; ++i )
			{
				if ( resting->points[i].separation < restSep )
				{
					restSep = resting->points[i].separation;
				}
			}
			float cutoff = b3MinFloat( hullBottom, hullBottom - restSep + 0.25f * linearSlop );
			for ( int i = 0; i < count; ++i )
			{
				b3VoxelCandManifold* cm = items + i;
				if ( cm->pointCount == 0 || cm == resting )
				{
					continue;
				}
				float c = b3Dot( cm->normal, n );
				float height = ( n.x >= 0.0f ? cm->rectBounds.upperBound.x : cm->rectBounds.lowerBound.x ) * n.x +
							   ( n.y >= 0.0f ? cm->rectBounds.upperBound.y : cm->rectBounds.lowerBound.y ) * n.y +
							   ( n.z >= 0.0f ? cm->rectBounds.upperBound.z : cm->rectBounds.lowerBound.z ) * n.z;
				if ( ( c <= 0.0f || c * c < cosSqTol ) && height < cutoff )
				{
					cm->pointCount = 0;
				}
			}
		}
	}

	typedef struct b3VoxCluster
	{
		b3Vec3 normal;
		b3Vec3 refPoint;
		int sliceIndex;
		uint8_t faceCode;
		int pointCount;
		int pointCapacity;
		float minSeparation;
		b3LocalManifoldPoint* points;
	} b3VoxCluster;

	b3VoxCluster* clusters = (b3VoxCluster*)b3Bump( arena, count * (int)sizeof( b3VoxCluster ) );
	int* membership = (int*)b3Bump( arena, count * (int)sizeof( int ) );
	int clusterCount = 0;
	int totalPts = 0;
	const float planeTol = 0.5f * linearSlop;

	for ( int i = 0; i < count; ++i )
	{
		const b3VoxelCandManifold* cm = items + i;
		if ( cm->pointCount <= 0 )
		{
			membership[i] = B3_NULL_INDEX;
			continue;
		}
		totalPts += cm->pointCount;

		int found = B3_NULL_INDEX;
		for ( int j = 0; j < clusterCount; ++j )
		{
			if ( b3Dot( clusters[j].normal, cm->normal ) > B3_VOXEL_CLUSTER_DOT &&
				 b3AbsFloat( b3Dot( clusters[j].normal, b3Sub( cm->points[0].point, clusters[j].refPoint ) ) ) <= planeTol )
			{
				found = j;
				break;
			}
		}
		if ( found != B3_NULL_INDEX )
		{
			membership[i] = found;
			clusters[found].pointCapacity += cm->pointCount;
			for ( int k = 0; k < cm->pointCount; ++k )
			{
				clusters[found].minSeparation = b3MinFloat( clusters[found].minSeparation, cm->points[k].separation );
			}
		}
		else
		{
			b3VoxCluster* cl = clusters + clusterCount;
			cl->normal = cm->normal;
			cl->refPoint = cm->points[0].point;
			cl->sliceIndex = cm->sliceIndex;
			cl->faceCode = cm->faceCode;
			cl->pointCount = 0;
			cl->pointCapacity = cm->pointCount;
			cl->minSeparation = FLT_MAX;
			for ( int k = 0; k < cm->pointCount; ++k )
			{
				cl->minSeparation = b3MinFloat( cl->minSeparation, cm->points[k].separation );
			}
			membership[i] = clusterCount;
			clusterCount++;
		}
	}

	if ( clusterCount == 0 || totalPts == 0 )
	{
		return 0;
	}

	// #227 8-octant culling + deepest-separation cap to maxManifolds (<= B3_MAX_MANIFOLDS).
	if ( clusterCount > maxManifolds )
	{
		int* remap = (int*)b3Bump( arena, clusterCount * (int)sizeof( int ) );
		for ( int i = 0; i < clusterCount; ++i )
		{
			remap[i] = B3_NULL_INDEX;
		}
		int kept = 0;
		if ( maxManifolds >= 8 )
		{
			int octant[8];
			for ( int o = 0; o < 8; ++o ) octant[o] = B3_NULL_INDEX;
			for ( int i = 0; i < clusterCount; ++i )
			{
				b3Vec3 nB = b3InvRotateVector( xfBtoA.q, clusters[i].normal );
				int o = ( nB.x > 0.0f ? 1 : 0 ) | ( nB.y > 0.0f ? 2 : 0 ) | ( nB.z > 0.0f ? 4 : 0 );
				int best = octant[o];
				if ( best == B3_NULL_INDEX || clusters[i].minSeparation < clusters[best].minSeparation )
				{
					octant[o] = i;
				}
			}
			for ( int o = 0; o < 8; ++o )
			{
				if ( octant[o] != B3_NULL_INDEX )
				{
					remap[octant[o]] = 0;
					kept++;
				}
			}
		}
		while ( kept < maxManifolds )
		{
			int best = B3_NULL_INDEX;
			for ( int i = 0; i < clusterCount; ++i )
			{
				if ( remap[i] != B3_NULL_INDEX )
				{
					continue;
				}
				if ( best == B3_NULL_INDEX || clusters[i].minSeparation < clusters[best].minSeparation )
				{
					best = i;
				}
			}
			if ( best == B3_NULL_INDEX )
			{
				break;
			}
			remap[best] = 0;
			kept++;
		}
		kept = 0;
		for ( int i = 0; i < clusterCount; ++i )
		{
			if ( remap[i] != B3_NULL_INDEX )
			{
				clusters[kept] = clusters[i];
				remap[i] = kept;
				kept++;
			}
		}
		for ( int i = 0; i < count; ++i )
		{
			if ( membership[i] != B3_NULL_INDEX )
			{
				membership[i] = remap[membership[i]];
			}
		}
		clusterCount = kept;
	}

	b3LocalManifoldPoint* pool = (b3LocalManifoldPoint*)b3Bump( arena, totalPts * (int)sizeof( b3LocalManifoldPoint ) );
	int offset = 0;
	for ( int i = 0; i < clusterCount; ++i )
	{
		clusters[i].points = pool + offset;
		clusters[i].pointCount = 0;
		offset += clusters[i].pointCapacity;
	}

	for ( int i = 0; i < count; ++i )
	{
		int ci = membership[i];
		if ( ci == B3_NULL_INDEX )
		{
			continue;
		}
		b3VoxCluster* cl = clusters + ci;
		const b3VoxelCandManifold* cm = items + i;
		for ( int k = 0; k < cm->pointCount; ++k )
		{
			cl->points[cl->pointCount++] = cm->points[k];
		}
	}

	for ( int i = 0; i < clusterCount; ++i )
	{
		b3VoxCluster* cl = clusters + i;
		int reduced = b3ReduceManifoldCluster( cl->points, cl->pointCount, cl->normal, arena );
		b3Manifold* dst = outManifolds + i;
		*dst = (b3Manifold){ 0 };
		dst->normal = cl->normal;
		dst->pointCount = reduced;
		for ( int k = 0; k < reduced; ++k )
		{
			const b3LocalManifoldPoint* src = cl->points + k;
			b3ManifoldPoint* mp = dst->points + k;
			mp->anchorA = src->point;
			mp->anchorB = src->point;
			mp->separation = src->separation;
			mp->featureId = b3VoxMakeFeatureId( (int)cl->faceCode, cl->sliceIndex, src->pair );
			mp->triangleIndex = src->triangleIndex;
		}
	}

	return clusterCount;
}

static bool b3CommitVoxelContact( b3World* world, b3Contact* contact, const b3Shape* shapeA, const b3WorldTransform* xfA,
								  const b3Shape* shapeB, const b3WorldTransform* xfB, b3Vec3 localCenterB,
								  const b3Manifold* localManifolds, int manifoldCount, bool voxelIsA, bool flipOutput,
								  const b3VoxelData* voxelData, float radiusB )
{
	if ( manifoldCount == 0 )
	{
		if ( contact->manifoldCount > 0 )
		{
			b3ResizeContactManifolds( world, contact, 0 );
		}
		return false;
	}

	int oldCount = contact->manifoldCount;
	B3_ASSERT( oldCount <= B3_MAX_MANIFOLDS );
	b3Manifold oldManifolds[B3_MAX_MANIFOLDS];
	if ( oldCount > 0 )
	{
		memcpy( oldManifolds, contact->manifolds, (size_t)oldCount * sizeof( b3Manifold ) );
	}

	b3ResizeContactManifolds( world, contact, manifoldCount );
	b3Manifold* manifolds = contact->manifolds;

	b3WorldTransform xfRef = voxelIsA ? *xfA : *xfB;
	b3WorldTransform xfOther = voxelIsA ? *xfB : *xfA;
	b3Matrix3 rotRef = b3MakeMatrixFromQuat( xfRef.q );
	b3Vec3 deltaRefMinusOther = b3SubPos( xfRef.p, xfOther.p );
	b3Vec3 comOffsetB = b3RotateVector( xfB->q, localCenterB );
	uint8_t ownerFlag = voxelIsA ? 0u : (uint8_t)b3_meshContactTriangleB;

	float warmDistSq = ( 0.25f * voxelData->cellSize ) * ( 0.25f * voxelData->cellSize );
	bool consumed[B3_MAX_MANIFOLDS] = { 0 };

	for ( int i = 0; i < manifoldCount; ++i )
	{
		const b3Manifold* srcM = localManifolds + i;
		b3Manifold* dstM = manifolds + i;
		dstM->pointCount = srcM->pointCount;

		b3Vec3 worldN = b3MulMV( rotRef, srcM->normal );
		if ( flipOutput )
		{
			worldN = b3Neg( worldN );
		}
		dstM->normal = worldN;

		int bestIdx = B3_NULL_INDEX;
		float bestDot = B3_VOXEL_NORMAL_MATCH_DOT;
		for ( int j = 0; j < oldCount; ++j )
		{
			if ( consumed[j] )
			{
				continue;
			}
			float dot = b3Dot( oldManifolds[j].normal, worldN );
			if ( dot > bestDot )
			{
				bestDot = dot;
				bestIdx = j;
			}
		}

		b3Manifold* matched = NULL;
		bool oldUsed[B3_MAX_MANIFOLD_POINTS] = { 0 };
		if ( bestIdx != B3_NULL_INDEX )
		{
			matched = oldManifolds + bestIdx;
			dstM->frictionImpulse = matched->frictionImpulse;
			dstM->rollingImpulse = matched->rollingImpulse;
			dstM->twistImpulse = matched->twistImpulse;
			consumed[bestIdx] = true;
		}

		for ( int k = 0; k < srcM->pointCount; ++k )
		{
			const b3ManifoldPoint* sp = srcM->points + k;
			b3ManifoldPoint* dp = dstM->points + k;
			b3Vec3 aRef = b3MulMV( rotRef, sp->anchorA );
			b3Vec3 aOther = b3Add( aRef, deltaRefMinusOther );
			if ( voxelIsA )
			{
				dp->anchorA = aRef;
				dp->anchorB = aOther;
			}
			else
			{
				dp->anchorA = aOther;
				dp->anchorB = aRef;
			}
			dp->separation = sp->separation;
			dp->featureId = sp->featureId;
			dp->triangleIndex = sp->triangleIndex;
			dp->meshFlags = ownerFlag;
		}

		if ( matched != NULL )
		{
			// Pass 1: exact featureId (persists across cell/brick/tile boundaries on the same plane!).
			for ( int k = 0; k < dstM->pointCount; ++k )
			{
				b3ManifoldPoint* dp = dstM->points + k;
				for ( int m = 0; m < matched->pointCount; ++m )
				{
					if ( !oldUsed[m] && dp->featureId == matched->points[m].featureId )
					{
						dp->normalImpulse = matched->points[m].normalImpulse;
						dp->persisted = true;
						oldUsed[m] = true;
						break;
					}
				}
			}
			// Pass 2: anchorB proximity fallback for swapped clip edges.
			// oldManifolds hold anchorB relative to bodyB CoM (contact.c subtracts centerB),
			// whereas dp->anchorB is still relative to xfB->p until b3UpdateContact finishes.
			for ( int k = 0; k < dstM->pointCount; ++k )
			{
				b3ManifoldPoint* dp = dstM->points + k;
				if ( dp->persisted )
				{
					continue;
				}
				b3Vec3 dpAnchorBCom = b3Sub( dp->anchorB, comOffsetB );
				float bestD2 = warmDistSq;
				int bestM = B3_NULL_INDEX;
				for ( int m = 0; m < matched->pointCount; ++m )
				{
					if ( oldUsed[m] )
					{
						continue;
					}
					float d2 = b3DistanceSquared( dpAnchorBCom, matched->points[m].anchorB );
					if ( d2 < bestD2 )
					{
						bestD2 = d2;
						bestM = m;
					}
				}
				if ( bestM != B3_NULL_INDEX )
				{
					dp->normalImpulse = matched->points[bestM].normalImpulse;
					dp->persisted = true;
					oldUsed[bestM] = true;
				}
			}
		}
	}

	const b3SurfaceMaterial* matsA = b3GetShapeMaterials( shapeA );
	const b3SurfaceMaterial* matsB = b3GetShapeMaterials( shapeB );
	const b3SurfaceMaterial* matVoxel = voxelIsA ? matsA : matsB;
	const b3SurfaceMaterial* matOther = voxelIsA ? matsB : matsA;
	int voxelMatCount = voxelIsA ? shapeA->materialCount : shapeB->materialCount;
	const b3Shape* otherShape = voxelIsA ? shapeB : shapeA;
	int otherMatCount = otherShape->materialCount;
	const b3VoxelData* otherVoxel = ( otherShape->type == b3_voxelShape ) ? otherShape->voxel : NULL;
	b3Vec3 tangentVoxel = b3Vec3_zero;
	b3Vec3 tangentOther = matOther[0].tangentVelocity;

	if ( voxelMatCount > 1 && voxelData->brickMaterials != NULL )
	{
		float friction = 0.0f;
		float restitution = 0.0f;
		float maxRollingResistance = 0.0f;
		float samples = 0.0f;
		b3Vec3 sumTanOther = b3Vec3_zero;
		b3Transform xfRefToOther = b3InvMulWorldTransforms( xfOther, xfRef );
		for ( int i = 0; i < manifoldCount; ++i )
		{
			for ( int k = 0; k < manifolds[i].pointCount; ++k )
			{
				int gx, gy, gz, fc;
				int mi = 0;
				if ( b3UnpackVoxelHit( voxelData, manifolds[i].points[k].triangleIndex, &gx, &gy, &gz, &fc ) )
				{
					mi = (int)voxelData->brickMaterials[b3VoxelDirIndex( voxelData, gx >> 3, gy >> 3, gz >> 3 )];
				}
				mi = b3ClampInt( mi, 0, voxelMatCount - 1 );
				b3SurfaceMaterial mv = matVoxel[mi];
				b3SurfaceMaterial mo = matOther[0];
				if ( otherVoxel != NULL && otherMatCount > 1 && otherVoxel->brickMaterials != NULL )
				{
					b3Vec3 localPtRef = b3InvRotateVector( xfRef.q, voxelIsA ? manifolds[i].points[k].anchorA : manifolds[i].points[k].anchorB );
					b3Vec3 localPtOther = b3TransformPoint( xfRefToOther, localPtRef );
					int ox = b3ClampInt( (int)floorf( ( localPtOther.x - otherVoxel->origin.x ) * otherVoxel->invCellSize ), 0, otherVoxel->cellCountX - 1 );
					int oy = b3ClampInt( (int)floorf( ( localPtOther.y - otherVoxel->origin.y ) * otherVoxel->invCellSize ), 0, otherVoxel->cellCountY - 1 );
					int oz = b3ClampInt( (int)floorf( ( localPtOther.z - otherVoxel->origin.z ) * otherVoxel->invCellSize ), 0, otherVoxel->cellCountZ - 1 );
					int oi = (int)otherVoxel->brickMaterials[b3VoxelDirIndex( otherVoxel, ox >> 3, oy >> 3, oz >> 3 )];
					mo = matOther[b3ClampInt( oi, 0, otherMatCount - 1 )];
				}
				friction += world->frictionCallback( mv.friction, mv.userMaterialId, mo.friction, mo.userMaterialId );
				restitution += world->restitutionCallback( mv.restitution, mv.userMaterialId, mo.restitution, mo.userMaterialId );
				maxRollingResistance = b3MaxFloat( maxRollingResistance, b3MaxFloat( mv.rollingResistance, mo.rollingResistance ) );
				tangentVoxel = b3Add( tangentVoxel, mv.tangentVelocity );
				sumTanOther = b3Add( sumTanOther, mo.tangentVelocity );
				samples += 1.0f;
			}
		}
		float invS = samples > 0.0f ? ( 1.0f / samples ) : 1.0f;
		contact->friction = friction * invS;
		contact->restitution = restitution * invS;
		contact->rollingResistance = maxRollingResistance * radiusB;
		tangentVoxel = b3MulSV( invS, tangentVoxel );
		tangentOther = b3MulSV( invS, sumTanOther );
	}
	else
	{
		contact->friction = world->frictionCallback( matVoxel[0].friction, matVoxel[0].userMaterialId, matOther[0].friction,
													 matOther[0].userMaterialId );
		contact->restitution = world->restitutionCallback( matVoxel[0].restitution, matVoxel[0].userMaterialId,
														   matOther[0].restitution, matOther[0].userMaterialId );
		contact->rollingResistance = b3MaxFloat( matVoxel[0].rollingResistance, matOther[0].rollingResistance ) * radiusB;
		tangentVoxel = matVoxel[0].tangentVelocity;
	}

	b3Vec3 tvRef = b3RotateVector( xfRef.q, tangentVoxel );
	b3Vec3 tvOther = b3RotateVector( xfOther.q, tangentOther );
	contact->tangentVelocity = voxelIsA ? b3Sub( tvRef, tvOther ) : b3Sub( tvOther, tvRef );

	if ( world->preSolveFcn != NULL && ( contact->flags & b3_simEnablePreSolveEvents ) != 0 )
	{
		b3ShapeId shapeIdA = { shapeA->id + 1, world->worldId, shapeA->generation };
		b3ShapeId shapeIdB = { shapeB->id + 1, world->worldId, shapeB->generation };
		b3Pos point = b3OffsetPos( xfA->p, contact->manifolds[0].points[0].anchorA );
		b3Vec3 normal = contact->manifolds[0].normal;
		if ( !world->preSolveFcn( shapeIdA, shapeIdB, point, normal, world->preSolveContext ) )
		{
			b3ResizeContactManifolds( world, contact, 0 );
			contact->flags &= ~b3_relativeTransformValid;
			return false;
		}
	}

	if ( ( shapeA->flags & b3_enableHitEvents ) || ( shapeB->flags & b3_enableHitEvents ) )
	{
		contact->flags |= b3_simEnableHitEvent;
	}
	else
	{
		contact->flags &= ~b3_simEnableHitEvent;
	}

	return true;
}

static int b3CollideVoxelInternalSpec( b3Manifold* outManifolds, int maxManifolds, const b3VoxelData* data,
										const b3Shape* shapeB, b3Transform xfBtoA, float specDist, b3Arena* arena )
{
	if ( data == NULL || data->solidCellCount <= 0 || maxManifolds <= 0 )
	{
		return 0;
	}

	const float linearSlop = B3_LINEAR_SLOP;

	b3VoxelCandList cands = {
		.arena = arena,
		.items = (b3VoxelCandManifold*)b3Bump( arena, B3_VOXEL_INITIAL_CAND_CAP * (int)sizeof( b3VoxelCandManifold ) ),
		.count = 0,
		.capacity = B3_VOXEL_INITIAL_CAND_CAP,
	};

	const b3HullData* hullB = NULL;
	float radiusB = 0.0f;
	switch ( shapeB->type )
	{
		case b3_sphereShape:
			radiusB = shapeB->sphere.radius;
			b3GatherVoxelSphereCandidates( &cands, data, &shapeB->sphere, xfBtoA, specDist );
			break;
		case b3_capsuleShape:
			radiusB = shapeB->capsule.radius;
			b3GatherVoxelCapsuleCandidates( &cands, data, &shapeB->capsule, xfBtoA, specDist, linearSlop );
			break;
		case b3_hullShape:
			hullB = shapeB->hull;
			radiusB = hullB->innerRadius;
			b3GatherVoxelHullCandidates( &cands, data, hullB, xfBtoA, specDist, linearSlop );
			break;
		default:
			return 0;
	}

	int count = b3FinalizeVoxelClusters( outManifolds, maxManifolds, &cands, hullB, xfBtoA, linearSlop, arena );

	// Solid interior containment fallback: eject bodies embedded inside solid bricks
	// (including spheres whose center is embedded even if touching an adjacent wall).
	bool sphereEmbedded = false;
	if ( shapeB->type == b3_sphereShape )
	{
		b3Vec3 cA = b3TransformPoint( xfBtoA, shapeB->sphere.center );
		int sx = (int)floorf( ( cA.x - data->origin.x ) * data->invCellSize );
		int sy = (int)floorf( ( cA.y - data->origin.y ) * data->invCellSize );
		int sz = (int)floorf( ( cA.z - data->origin.z ) * data->invCellSize );
		sphereEmbedded = (unsigned)sx < (unsigned)data->cellCountX &&
						 (unsigned)sy < (unsigned)data->cellCountY &&
						 (unsigned)sz < (unsigned)data->cellCountZ &&
						 b3VoxelGetCellInterior( data, sx, sy, sz );
	}
	if ( count == 0 || sphereEmbedded )
	{
		b3Vec3 samples[3];
		int sampleCount = 1;
		if ( shapeB->type == b3_capsuleShape )
		{
			samples[0] = b3TransformPoint( xfBtoA, shapeB->capsule.center1 );
			samples[1] = b3TransformPoint( xfBtoA, b3GetShapeCentroid( shapeB ) );
			samples[2] = b3TransformPoint( xfBtoA, shapeB->capsule.center2 );
			sampleCount = 3;
		}
		else
		{
			samples[0] = b3TransformPoint( xfBtoA, b3GetShapeCentroid( shapeB ) );
		}

		bool foundEsc = false;
		b3Vec3 bestCenter = b3Vec3_zero;
		b3Vec3 bestEscN = b3Vec3_zero;
		float bestEscDist = -1.0f;
		int bestX = 0, bestY = 0, bestZ = 0;
		for ( int si = 0; si < sampleCount; ++si )
		{
			b3Vec3 escN;
			float escDist;
			int ex, ey, ez;
			if ( b3VoxelFindEscape( data, samples[si], &escN, &escDist, &ex, &ey, &ez ) && escDist > bestEscDist )
			{
				foundEsc = true;
				bestCenter = samples[si];
				bestEscN = escN;
				bestEscDist = escDist;
				bestX = ex;
				bestY = ey;
				bestZ = ez;
			}
		}
		if ( foundEsc )
		{
			b3Manifold* m = outManifolds;
			*m = (b3Manifold){ 0 };
			m->normal = bestEscN;
			m->pointCount = 1;
			float sep = -( bestEscDist + radiusB );
			m->points[0].anchorA = b3MulAdd( bestCenter, bestEscDist, bestEscN );
			m->points[0].anchorB = m->points[0].anchorA;
			m->points[0].separation = sep;
			m->points[0].featureId = b3VoxMakeFeatureId( b3_voxelFaceCornerOrInterior, ( bestX + bestY + bestZ ) & 0x1FFF,
														 b3FeaturePair_single );
			m->points[0].triangleIndex = b3PackVoxelHit( data, bestX, bestY, bestZ, b3_voxelFaceCornerOrInterior );
			count = 1;
		}
	}

	return count;
}

int b3CollideVoxelInternal( b3Manifold* outManifolds, int maxManifolds, const b3VoxelData* data,
							const b3Shape* shapeB, b3Transform xfBtoA, bool enableSpeculative, b3Arena* arena )
{
	return b3CollideVoxelInternalSpec( outManifolds, maxManifolds, data, shapeB, xfBtoA,
									   enableSpeculative ? B3_SPECULATIVE_DISTANCE : 0.0f, arena );
}

static inline b3AABB b3VoxelQueryBoxForShape( const b3Shape* shapeB, b3Transform xfBtoA, float specDist, bool* outValid )
{
	b3AABB localBox;
	switch ( shapeB->type )
	{
		case b3_sphereShape:
		{
			float r = shapeB->sphere.radius;
			b3Vec3 rv = { r, r, r };
			localBox.lowerBound = b3Sub( shapeB->sphere.center, rv );
			localBox.upperBound = b3Add( shapeB->sphere.center, rv );
			break;
		}
		case b3_capsuleShape:
		{
			float r = shapeB->capsule.radius;
			b3Vec3 rv = { r, r, r };
			localBox.lowerBound = b3Sub( b3Min( shapeB->capsule.center1, shapeB->capsule.center2 ), rv );
			localBox.upperBound = b3Add( b3Max( shapeB->capsule.center1, shapeB->capsule.center2 ), rv );
			break;
		}
		case b3_hullShape:
			localBox = shapeB->hull->aabb;
			break;
		default:
			*outValid = false;
			return (b3AABB){ 0 };
	}

	*outValid = true;
	return b3AABB_Inflate( b3AABB_Transform( xfBtoA, localBox ), specDist + 1.0e-5f );
}

bool b3ComputeVoxelManifolds( b3World* world, b3Contact* contact, const b3Shape* shapeA, const b3WorldTransform* transformA,
							  const b3Shape* shapeB, const b3WorldTransform* transformB, b3Vec3 localCenterB,
							  bool enableSpeculative, bool flip, const b3Transform* cachedXfBtoA,
							  const b3Arena* parentArena )
{
	b3Transform xfBtoA = cachedXfBtoA != NULL ? *cachedXfBtoA : b3InvMulWorldTransforms( *transformA, *transformB );
	const float specDist = enableSpeculative ? B3_SPECULATIVE_DISTANCE : 0.0f;
	bool validQueryBox = false;
	b3AABB qBox = b3VoxelQueryBoxForShape( shapeB, xfBtoA, specDist, &validQueryBox );
	if ( !validQueryBox )
	{
		if ( contact->manifoldCount > 0 )
		{
			b3ResizeContactManifolds( world, contact, 0 );
		}
		return false;
	}
	bool hasSolid = false;
	bool hasCand = b3VoxelHasContactCandidateInBox( shapeA->voxel, qBox, &hasSolid );
	if ( !hasCand && hasSolid && shapeB->type == b3_capsuleShape )
	{
		hasCand = b3VoxelCapsuleEndpointsInterior( shapeA->voxel, &shapeB->capsule, xfBtoA );
	}
	if ( !hasCand )
	{
		if ( contact->manifoldCount > 0 )
		{
			b3ResizeContactManifolds( world, contact, 0 );
		}
		return false;
	}

	b3Arena arena = *parentArena;
	b3Manifold localManifolds[B3_MAX_MANIFOLDS];
	int count = b3CollideVoxelInternal( localManifolds, B3_MAX_MANIFOLDS, shapeA->voxel, shapeB, xfBtoA,
										enableSpeculative, &arena );

	float radiusB = 0.0f;
	if ( shapeB->type == b3_sphereShape ) radiusB = shapeB->sphere.radius;
	else if ( shapeB->type == b3_capsuleShape ) radiusB = shapeB->capsule.radius;
	else if ( shapeB->type == b3_hullShape ) radiusB = shapeB->hull->innerRadius;

	return b3CommitVoxelContact( world, contact, flip ? shapeB : shapeA, flip ? transformB : transformA,
								 flip ? shapeA : shapeB, flip ? transformA : transformB, localCenterB,
								 localManifolds, count, !flip, flip, shapeA->voxel, radiusB );
}

bool b3ComputeVoxelPairManifolds( b3World* world, b3Contact* contact, const b3Shape* shapeA, const b3WorldTransform* transformA,
								  const b3Shape* shapeB, const b3WorldTransform* transformB, b3Vec3 localCenterB,
								  bool enableSpeculative, const b3Transform* cachedXfBtoA, const b3Arena* parentArena )
{
	const b3VoxelData* dataA = shapeA->voxel;
	const b3VoxelData* dataB = shapeB->voxel;
	if ( dataA == NULL || dataB == NULL || dataA->solidCellCount <= 0 || dataB->solidCellCount <= 0 )
	{
		if ( contact->manifoldCount > 0 )
		{
			b3ResizeContactManifolds( world, contact, 0 );
		}
		return false;
	}

	// Orient B as the smaller shape (fewer surface bricks / cells) for asymmetric pruning.
	int surfA = dataA->surfaceBrickCount;
	int surfB = dataB->surfaceBrickCount;
	B3_ASSERT( surfA >= 0 && surfB >= 0 );
	bool swapped = ( surfB > surfA ) || ( surfB == surfA && dataB->solidCellCount > dataA->solidCellCount );

	const b3Shape* refShape = swapped ? shapeB : shapeA;
	const b3Shape* incShape = swapped ? shapeA : shapeB;
	const b3WorldTransform* xfRef = swapped ? transformB : transformA;
	const b3WorldTransform* xfInc = swapped ? transformA : transformB;

	b3Transform xfIncToRef;
	if ( cachedXfBtoA != NULL )
	{
		xfIncToRef = swapped ? b3InvertTransform( *cachedXfBtoA ) : *cachedXfBtoA;
	}
	else
	{
		xfIncToRef = b3InvMulWorldTransforms( *xfRef, *xfInc );
	}
	const float linearSlop = B3_LINEAR_SLOP;
	const float specDist = enableSpeculative ? B3_SPECULATIVE_DISTANCE : 0.0f;

	b3AABB qBox = b3AABB_Inflate( b3AABB_Transform( xfIncToRef, incShape->voxel->tightLocalAABB ), specDist + 1.0e-5f );
	if ( !b3VoxelHasContactCandidateInBox( refShape->voxel, qBox, NULL ) )
	{
		if ( contact->manifoldCount > 0 )
		{
			b3ResizeContactManifolds( world, contact, 0 );
		}
		return false;
	}

	b3Arena arena = *parentArena;

	b3VoxelCandList cands = {
		.arena = &arena,
		.items = (b3VoxelCandManifold*)b3Bump( &arena, B3_VOXEL_INITIAL_CAND_CAP * (int)sizeof( b3VoxelCandManifold ) ),
		.count = 0,
		.capacity = B3_VOXEL_INITIAL_CAND_CAP,
	};
	b3GatherVoxelPairCandidates( &cands, refShape->voxel, incShape->voxel, xfIncToRef, specDist, linearSlop );

	b3Manifold localManifolds[B3_MAX_MANIFOLDS];
	int count = b3FinalizeVoxelClusters( localManifolds, B3_MAX_MANIFOLDS, &cands, NULL, xfIncToRef, linearSlop, &arena );

	// Solid interior containment fallback when a smaller voxel grid is embedded inside a BRICK_FULL region.
	if ( count == 0 )
	{
		b3Vec3 centerInRef = b3TransformPoint( xfIncToRef, b3AABB_Center( incShape->voxel->tightLocalAABB ) );
		b3Vec3 escN;
		float escDist;
		int ex, ey, ez;
		if ( b3VoxelFindEscape( refShape->voxel, centerInRef, &escN, &escDist, &ex, &ey, &ez ) )
		{
			b3Vec3 incExt = b3AABB_Extents( incShape->voxel->tightLocalAABB );
			float rInc = b3MinFloat( incExt.x, b3MinFloat( incExt.y, incExt.z ) );
			b3Manifold* m = localManifolds;
			*m = (b3Manifold){ 0 };
			m->normal = escN;
			m->pointCount = 1;
			m->points[0].anchorA = b3MulAdd( centerInRef, escDist, escN );
			m->points[0].anchorB = m->points[0].anchorA;
			m->points[0].separation = -( escDist + rInc );
			m->points[0].featureId = b3VoxMakeFeatureId( b3_voxelFaceCornerOrInterior, ( ex + ey + ez ) & 0x1FFF,
														 b3FeaturePair_single );
			m->points[0].triangleIndex = b3PackVoxelHit( refShape->voxel, ex, ey, ez, b3_voxelFaceCornerOrInterior );
			count = 1;
		}
	}

	return b3CommitVoxelContact( world, contact, shapeA, transformA, shapeB, transformB, localCenterB,
								 localManifolds, count, !swapped, swapped, refShape->voxel,
								 incShape->voxel->cellSize * 0.5f );
}

int b3CollideVoxelAndShapeSpec( b3Manifold* manifolds, int capacity, const b3VoxelData* data, const b3Shape* shapeB,
								b3Transform transformBtoA, float specDist )
{
	if ( capacity <= 0 )
	{
		return 0;
	}
	_Alignas( B3_ARENA_ALIGNMENT ) char stackBuf[16 * 1024];
	b3ArenaSharedState shared = { 0 };
	b3Arena arena = {
		.memory = stackBuf,
		.capacity = (int)sizeof( stackBuf ),
		.index = 0,
		.shared = &shared,
	};
	int count = b3CollideVoxelInternalSpec( manifolds, b3MinInt( capacity, B3_MAX_MANIFOLDS ), data, shapeB,
											transformBtoA, b3MaxFloat( 0.0f, specDist ), &arena );
	for ( int i = 0; i < shared.overflows.count; ++i )
	{
		b3Free( shared.overflows.data[i].data, shared.overflows.data[i].size );
	}
	if ( shared.overflows.data != NULL )
	{
		b3Array_Destroy( shared.overflows );
	}
	return count;
}

int b3CollideVoxelAndShape( b3Manifold* manifolds, int capacity, const b3VoxelData* data, const b3Shape* shapeB,
							b3Transform transformBtoA, bool enableSpeculative )
{
	return b3CollideVoxelAndShapeSpec( manifolds, capacity, data, shapeB, transformBtoA,
									   enableSpeculative ? B3_SPECULATIVE_DISTANCE : 0.0f );
}
