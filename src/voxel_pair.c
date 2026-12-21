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

static int b3CollideVoxelInternal( b3Manifold* outManifolds, int maxManifolds, const b3VoxelData* data,
								   const b3Shape* shapeB, b3Transform xfBtoA, bool enableSpeculative, b3Arena* arena )
{
	if ( data == NULL || data->solidCellCount <= 0 || maxManifolds <= 0 )
	{
		return 0;
	}

	const float linearSlop = B3_LINEAR_SLOP;
	const float specDist = enableSpeculative ? B3_SPECULATIVE_DISTANCE : 0.0f;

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

int b3CollideVoxelAndShape( b3Manifold* manifolds, int capacity, const b3VoxelData* data, const b3Shape* shapeB,
							b3Transform transformBtoA, bool enableSpeculative )
{
	if ( capacity <= 0 )
	{
		return 0;
	}
	_Alignas( B3_ARENA_ALIGNMENT ) char stackBuf[64 * 1024];
	b3ArenaSharedState shared = { 0 };
	b3Arena arena = {
		.memory = stackBuf,
		.capacity = (int)sizeof( stackBuf ),
		.index = 0,
		.shared = &shared,
	};
	int count = b3CollideVoxelInternal( manifolds, b3MinInt( capacity, B3_MAX_MANIFOLDS ), data, shapeB, transformBtoA,
										enableSpeculative, &arena );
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

static inline float b3VoxVecAxisQ( b3Vec3 v, int axis )
{
	return axis == 0 ? v.x : ( axis == 1 ? v.y : v.z );
}

static inline void b3VoxSetVecAxisQ( b3Vec3* v, int axis, float val )
{
	if ( axis == 0 ) v->x = val;
	else if ( axis == 1 ) v->y = val;
	else v->z = val;
}

static float b3VoxSegmentToRect( b3Vec3 p1, b3Vec3 p2, int wAxis, int uAxis, int vAxis, float wPlane,
								  float uMin, float uMax, float vMin, float vMax, b3Vec3* outSeg, b3Vec3* outRect )
{
	b3Vec3 d = b3Sub( p2, p1 );
	float p1w = b3VoxVecAxisQ( p1, wAxis );
	float dw = b3VoxVecAxisQ( d, wAxis );
	if ( b3AbsFloat( dw ) > 1.0e-12f )
	{
		float t = ( wPlane - p1w ) / dw;
		if ( t >= 0.0f && t <= 1.0f )
		{
			b3Vec3 hp = b3MulAdd( p1, t, d );
			float hu = b3VoxVecAxisQ( hp, uAxis );
			float hv = b3VoxVecAxisQ( hp, vAxis );
			if ( hu >= uMin && hu <= uMax && hv >= vMin && hv <= vMax )
			{
				*outSeg = hp;
				*outRect = hp;
				return 0.0f;
			}
		}
	}
	else if ( b3AbsFloat( p1w - wPlane ) <= 1.0e-12f )
	{
		float u1 = b3VoxVecAxisQ( p1, uAxis ), v1 = b3VoxVecAxisQ( p1, vAxis );
		if ( u1 >= uMin && u1 <= uMax && v1 >= vMin && v1 <= vMax )
		{
			*outSeg = p1;
			*outRect = p1;
			return 0.0f;
		}
	}

	b3Vec3 bestS = p1;
	b3Vec3 bestR = b3Vec3_zero;
	b3VoxSetVecAxisQ( &bestR, wAxis, wPlane );
	b3VoxSetVecAxisQ( &bestR, uAxis, b3ClampFloat( b3VoxVecAxisQ( p1, uAxis ), uMin, uMax ) );
	b3VoxSetVecAxisQ( &bestR, vAxis, b3ClampFloat( b3VoxVecAxisQ( p1, vAxis ), vMin, vMax ) );
	float bestD2 = b3DistanceSquared( p1, bestR );

	b3Vec3 r2 = b3Vec3_zero;
	b3VoxSetVecAxisQ( &r2, wAxis, wPlane );
	b3VoxSetVecAxisQ( &r2, uAxis, b3ClampFloat( b3VoxVecAxisQ( p2, uAxis ), uMin, uMax ) );
	b3VoxSetVecAxisQ( &r2, vAxis, b3ClampFloat( b3VoxVecAxisQ( p2, vAxis ), vMin, vMax ) );
	float d2 = b3DistanceSquared( p2, r2 );
	if ( d2 < bestD2 )
	{
		bestD2 = d2;
		bestS = p2;
		bestR = r2;
	}

	// Fast exit when both segment endpoints project inside the rectangle footprint.
	float p1u = b3VoxVecAxisQ( p1, uAxis ), p1v = b3VoxVecAxisQ( p1, vAxis );
	float p2u = b3VoxVecAxisQ( p2, uAxis ), p2v = b3VoxVecAxisQ( p2, vAxis );
	if ( p1u >= uMin && p1u <= uMax && p1v >= vMin && p1v <= vMax &&
		 p2u >= uMin && p2u <= uMax && p2v >= vMin && p2v <= vMax )
	{
		*outSeg = bestS;
		*outRect = bestR;
		return sqrtf( bestD2 );
	}

	// Only 4 perimeter edges of the 2D rectangle.
	b3Vec3 c00 = b3Vec3_zero, c10 = b3Vec3_zero, c11 = b3Vec3_zero, c01 = b3Vec3_zero;
	b3VoxSetVecAxisQ( &c00, wAxis, wPlane ); b3VoxSetVecAxisQ( &c00, uAxis, uMin ); b3VoxSetVecAxisQ( &c00, vAxis, vMin );
	b3VoxSetVecAxisQ( &c10, wAxis, wPlane ); b3VoxSetVecAxisQ( &c10, uAxis, uMax ); b3VoxSetVecAxisQ( &c10, vAxis, vMin );
	b3VoxSetVecAxisQ( &c11, wAxis, wPlane ); b3VoxSetVecAxisQ( &c11, uAxis, uMax ); b3VoxSetVecAxisQ( &c11, vAxis, vMax );
	b3VoxSetVecAxisQ( &c01, wAxis, wPlane ); b3VoxSetVecAxisQ( &c01, uAxis, uMin ); b3VoxSetVecAxisQ( &c01, vAxis, vMax );
	const b3Vec3 ev[4][2] = { { c00, c10 }, { c10, c11 }, { c11, c01 }, { c01, c00 } };
	for ( int e = 0; e < 4; ++e )
	{
		b3Vec3 ea = ev[e][0], eb = ev[e][1];
		b3Vec3 d2e = b3Sub( eb, ea );
		b3Vec3 r = b3Sub( p1, ea );
		float a = b3Dot( d, d );
		float ee = b3Dot( d2e, d2e );
		float f = b3Dot( d2e, r );
		float s = 0.0f, t = 0.0f;
		if ( a <= 1.0e-12f ) { t = b3ClampFloat( f / ee, 0.0f, 1.0f ); }
		else
		{
			float cc = b3Dot( d, r );
			float bb = b3Dot( d, d2e );
			float denom = a * ee - bb * bb;
			s = denom > 1.0e-12f * a * ee ? b3ClampFloat( ( bb * f - cc * ee ) / denom, 0.0f, 1.0f ) : 0.0f;
			t = ( bb * s + f ) / ee;
			if ( t < 0.0f ) { t = 0.0f; s = b3ClampFloat( -cc / a, 0.0f, 1.0f ); }
			else if ( t > 1.0f ) { t = 1.0f; s = b3ClampFloat( ( bb - cc ) / a, 0.0f, 1.0f ); }
		}
		b3Vec3 cs = b3MulAdd( p1, s, d );
		b3Vec3 cr = b3MulAdd( ea, t, d2e );
		float ed2 = b3DistanceSquared( cs, cr );
		if ( ed2 < bestD2 )
		{
			bestD2 = ed2;
			bestS = cs;
			bestR = cr;
		}
	}

	*outSeg = bestS;
	*outRect = bestR;
	return sqrtf( bestD2 );
}

// Fast brick-pruned mover collision emitting greedy-coalesced coplanar rectangle planes.
int b3CollideMoverAndVoxelAbove( b3PlaneResult* planes, int capacity, const b3VoxelData* data, const b3Capsule* mover,
								 float minY )
{
	if ( capacity <= 0 || data == NULL || data->solidCellCount <= 0 )
	{
		return 0;
	}

	float radius = mover->radius;
	b3Vec3 rVec = { radius, radius, radius };
	b3AABB moverBox = {
		b3Sub( b3Min( mover->center1, mover->center2 ), rVec ),
		b3Add( b3Max( mover->center1, mover->center2 ), rVec ),
	};
	if ( !b3AABB_Overlaps( moverBox, data->tightLocalAABB ) )
	{
		return 0;
	}

	float h = data->cellSize;
	float invH = data->invCellSize;
	int ix0 = b3MaxInt( 0, (int)floorf( ( moverBox.lowerBound.x - data->origin.x ) * invH ) );
	int iy0 = b3MaxInt( 0, (int)floorf( ( moverBox.lowerBound.y - data->origin.y ) * invH ) );
	int iz0 = b3MaxInt( 0, (int)floorf( ( moverBox.lowerBound.z - data->origin.z ) * invH ) );
	int ix1 = b3MinInt( data->cellCountX - 1, (int)floorf( ( moverBox.upperBound.x - data->origin.x ) * invH ) );
	int iy1 = b3MinInt( data->cellCountY - 1, (int)floorf( ( moverBox.upperBound.y - data->origin.y ) * invH ) );
	int iz1 = b3MinInt( data->cellCountZ - 1, (int)floorf( ( moverBox.upperBound.z - data->origin.z ) * invH ) );

	if ( minY > -FLT_MAX )
	{
		int minCellY = (int)ceilf( ( minY - 1.0e-4f - data->origin.y ) * invH ) - 1;
		iy0 = b3MaxInt( iy0, minCellY );
	}
	if ( ix0 > ix1 || iy0 > iy1 || iz0 > iz1 )
	{
		return 0;
	}

	int lo[3] = { ix0, iy0, iz0 };
	int hi[3] = { ix1, iy1, iz1 };
	uint64_t activeSlices[6];
	if ( !b3VoxelActiveFaceSlices( data, lo, hi, activeSlices ) )
	{
		return 0;
	}
	int planeCount = 0;

	// For each cardinal direction d = 0..5, coalesce exposed faces into 2D rectangles per active slice w.
	for ( int d = 0; d < 6 && planeCount < capacity; ++d )
	{
		int wAxis = d >> 1;
		int wSign = ( ( d & 1 ) == 0 ) ? 1 : -1;
		int uAxis = ( wAxis == 0 ) ? 1 : 0;
		int vAxis = ( wAxis == 2 ) ? 1 : 2;

		int w0 = lo[wAxis], w1 = hi[wAxis];
		int u0All = lo[uAxis], u1All = hi[uAxis];
		int v0All = lo[vAxis], v1All = hi[vAxis];
		bool useBits = ( w1 - w0 ) < 64;
		uint64_t wBits = activeSlices[d];
		if ( wBits == 0ULL )
		{
			continue;
		}

		for ( int w = w0; w <= w1 && planeCount < capacity; ++w )
		{
			if ( useBits )
			{
				if ( wBits == 0ULL ) break;
				int bit = (int)b3CTZ64( wBits );
				wBits &= wBits - 1ULL;
				w = w0 + bit;
				if ( w > w1 ) break;
			}
			float planeCoord = b3VoxVecAxisQ( data->origin, wAxis ) + (float)( w + ( wSign > 0 ? 1 : 0 ) ) * h;
			// Cull faces whose plane is behind both capsule centers (backside) or beyond radius.
			float c1w = b3VoxVecAxisQ( mover->center1, wAxis );
			float c2w = b3VoxVecAxisQ( mover->center2, wAxis );
			float minDistW = b3MinFloat( ( c1w - planeCoord ) * (float)wSign, ( c2w - planeCoord ) * (float)wSign );
			if ( minDistW > radius )
			{
				continue;
			}
			float maxDistW = b3MaxFloat( ( c1w - planeCoord ) * (float)wSign, ( c2w - planeCoord ) * (float)wSign );
			if ( maxDistW < 0.0f )
			{
				continue;
			}

			for ( int vTile = v0All; vTile <= v1All && planeCount < capacity; vTile += 32 )
			{
				int vEnd = b3MinInt( v1All, vTile + 31 );
				int vLen = vEnd - vTile + 1;
				for ( int uTile = u0All; uTile <= u1All && planeCount < capacity; uTile += 32 )
				{
					int uEnd = b3MinInt( u1All, uTile + 31 );
					int uLen = uEnd - uTile + 1;
					uint32_t mask[32];
					if ( !b3VoxelFillFaceTileMask( data, wAxis, wSign, uAxis, vAxis, w, uTile, uLen, vTile, vLen, mask ) )
					{
						continue;
					}

					for ( int dv = 0; dv < vLen && planeCount < capacity; ++dv )
					{
						while ( mask[dv] != 0u && planeCount < capacity )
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

							float u0 = b3VoxVecAxisQ( data->origin, uAxis ) + (float)( uTile + du0 ) * h;
							float u1 = b3VoxVecAxisQ( data->origin, uAxis ) + (float)( uTile + du0 + runLen ) * h;
							float v0 = b3VoxVecAxisQ( data->origin, vAxis ) + (float)( vTile + dv ) * h;
							float v1 = b3VoxVecAxisQ( data->origin, vAxis ) + (float)( vTile + dv1 ) * h;

							float rMaxY = ( wAxis == 1 ) ? planeCoord : ( ( uAxis == 1 ) ? u1 : v1 );
							if ( rMaxY < minY - 1.0e-4f )
							{
								continue;
							}

							b3Vec3 segPt, boxPt;
							float dist = b3VoxSegmentToRect( mover->center1, mover->center2, wAxis, uAxis, vAxis, planeCoord,
															 u0, u1, v0, v1, &segPt, &boxPt );
							if ( dist > radius )
							{
								continue;
							}

							b3Vec3 delta;
							b3Vec3 normal;
							float offset;
							if ( dist <= 1.0e-6f )
							{
								normal = b3_voxelFaceNormals[d];
								delta = b3Vec3_zero;
								float d1 = b3Dot( mover->center1, normal );
								float d2 = b3Dot( mover->center2, normal );
								float pen = b3Dot( boxPt, normal ) - b3MinFloat( d1, d2 );
								offset = radius + b3MaxFloat( 0.0f, pen );
							}
							else
							{
								delta = b3Sub( segPt, boxPt );
								normal = b3MulSV( 1.0f / dist, delta );
								offset = radius - dist;
							}

							int hitC[3];
							hitC[wAxis] = w;
							hitC[uAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxisQ( boxPt, uAxis ) - b3VoxVecAxisQ( data->origin, uAxis ) ) * invH ),
													  uTile + du0, uTile + du0 + runLen - 1 );
							hitC[vAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxisQ( boxPt, vAxis ) - b3VoxVecAxisQ( data->origin, vAxis ) ) * invH ),
													  vTile + dv, vTile + dv1 - 1 );

							int sVec[3] = { 0, 0, 0 };
							sVec[wAxis] = wSign;
							if ( b3VoxVecAxisQ( delta, uAxis ) > 1.0e-5f ) sVec[uAxis] = 1;
							else if ( b3VoxVecAxisQ( delta, uAxis ) < -1.0e-5f ) sVec[uAxis] = -1;
							if ( b3VoxVecAxisQ( delta, vAxis ) > 1.0e-5f ) sVec[vAxis] = 1;
							else if ( b3VoxVecAxisQ( delta, vAxis ) < -1.0e-5f ) sVec[vAxis] = -1;

							if ( sVec[uAxis] != 0 || sVec[vAxis] != 0 )
							{
								uint8_t fmask = b3VoxelCellExposedMaskFast( data, hitC[0], hitC[1], hitC[2] );
								if ( !b3VoxelVoronoiActive( data, hitC[0], hitC[1], hitC[2], fmask, sVec[0], sVec[1], sVec[2] ) )
								{
									continue;
								}
							}

							int faceCode = ( sVec[uAxis] == 0 && sVec[vAxis] == 0 ) ? d : b3_voxelFaceConvexEdge;
							b3Plane plane = { normal, offset };
							bool dup = false;
							for ( int pi = 0; pi < planeCount; ++pi )
							{
								if ( b3Dot( planes[pi].plane.normal, normal ) > 0.999f &&
									 b3AbsFloat( planes[pi].plane.offset - plane.offset ) <= 1.0e-4f )
								{
									dup = true;
									break;
								}
							}
							if ( dup )
							{
								continue;
							}
							int dIdx = b3VoxelDirIndex( data, hitC[0] >> 3, hitC[1] >> 3, hitC[2] >> 3 );
							planes[planeCount++] = (b3PlaneResult){
								.plane = plane,
								.point = boxPt,
								.triangleIndex = b3PackVoxelHit( data, hitC[0], hitC[1], hitC[2], faceCode ),
								.childIndex = 0,
								.materialIndex = (int)b3VoxelGetBrickMaterial( data, dIdx ),
							};
						}
					}
				}
			}
		}
	}

	return planeCount;
}

b3TOIOutput b3VoxelTimeOfImpact( const b3VoxelData* data, const b3Shape* shapeB, const b3Sweep* sweepA, const b3Sweep* sweepB,
								 float maxFraction )
{
	b3TOIOutput best = { 0 };
	best.fraction = maxFraction;
	if ( data == NULL || data->solidCellCount <= 0 )
	{
		return best;
	}

	b3Transform xfA = {
		.p = b3Sub( sweepA->c1, b3RotateVector( sweepA->q1, sweepA->localCenter ) ),
		.q = sweepA->q1,
	};
	b3Transform xfA2 = {
		.p = b3Sub( sweepA->c2, b3RotateVector( sweepA->q2, sweepA->localCenter ) ),
		.q = sweepA->q2,
	};
	b3Transform invXfA = b3InvertTransform( xfA );
	b3Transform invXfA2 = b3InvertTransform( xfA2 );

	b3AABB worldBounds = b3ComputeSweptShapeAABB( shapeB, sweepB, maxFraction );
	b3AABB localBounds = b3AABB_Union( b3AABB_Transform( invXfA, worldBounds ), b3AABB_Transform( invXfA2, worldBounds ) );
	if ( !b3AABB_Overlaps( localBounds, data->tightLocalAABB ) )
	{
		return best;
	}

	b3Vec3 localCentroidB = b3GetShapeCentroid( shapeB );
	float minExtent = b3ComputeShapeMinExtent( shapeB, localCentroidB );
	float fallbackRadius = b3MaxFloat( 0.5f * minExtent, B3_LINEAR_SLOP );

	b3Transform xfB1 = {
		.p = b3Sub( sweepB->c1, b3RotateVector( sweepB->q1, sweepB->localCenter ) ),
		.q = sweepB->q1,
	};
	b3Transform xfB2 = {
		.p = b3Sub( sweepB->c2, b3RotateVector( sweepB->q2, sweepB->localCenter ) ),
		.q = sweepB->q2,
	};
	b3Vec3 c1A = b3InvTransformPoint( xfA, b3TransformPoint( xfB1, localCentroidB ) );
	b3Vec3 c2A = b3InvTransformPoint( xfA2, b3TransformPoint( xfB2, localCentroidB ) );
	b3Vec3 cap1StartA = b3Vec3_zero, cap1EndA = b3Vec3_zero;
	b3Vec3 cap2StartA = b3Vec3_zero, cap2EndA = b3Vec3_zero;
	bool isCapsule = ( shapeB->type == b3_capsuleShape );
	if ( isCapsule )
	{
		cap1StartA = b3InvTransformPoint( xfA, b3TransformPoint( xfB1, shapeB->capsule.center1 ) );
		cap1EndA = b3InvTransformPoint( xfA2, b3TransformPoint( xfB2, shapeB->capsule.center1 ) );
		cap2StartA = b3InvTransformPoint( xfA, b3TransformPoint( xfB1, shapeB->capsule.center2 ) );
		cap2EndA = b3InvTransformPoint( xfA2, b3TransformPoint( xfB2, shapeB->capsule.center2 ) );
	}

	b3TOIInput input = { 0 };
	input.sweepA = *sweepA;
	input.sweepB = *sweepB;
	input.proxyB = b3MakeShapeProxy( shapeB );
	input.maxFraction = maxFraction;

	float h = data->cellSize;
	float invH = data->invCellSize;
	int lo[3] = {
		b3MaxInt( 0, (int)floorf( ( localBounds.lowerBound.x - data->origin.x ) * invH ) ),
		b3MaxInt( 0, (int)floorf( ( localBounds.lowerBound.y - data->origin.y ) * invH ) ),
		b3MaxInt( 0, (int)floorf( ( localBounds.lowerBound.z - data->origin.z ) * invH ) ),
	};
	int hi[3] = {
		b3MinInt( data->cellCountX - 1, (int)floorf( ( localBounds.upperBound.x - data->origin.x ) * invH ) ),
		b3MinInt( data->cellCountY - 1, (int)floorf( ( localBounds.upperBound.y - data->origin.y ) * invH ) ),
		b3MinInt( data->cellCountZ - 1, (int)floorf( ( localBounds.upperBound.z - data->origin.z ) * invH ) ),
	};
	if ( lo[0] > hi[0] || lo[1] > hi[1] || lo[2] > hi[2] )
	{
		return best;
	}

	// Coalesce exposed faces into zero-thickness 4-corner quads so sliding fast bodies never snag
	// on internal cell or chunk-seam edges during continuous collision.
	for ( int d = 0; d < 6; ++d )
	{
		int wAxis = d >> 1;
		int wSign = ( ( d & 1 ) == 0 ) ? 1 : -1;
		int uAxis = ( wAxis == 0 ) ? 1 : 0;
		int vAxis = ( wAxis == 2 ) ? 1 : 2;
		float c1w = b3VoxVecAxisQ( c1A, wAxis );
		float c2w = b3VoxVecAxisQ( c2A, wAxis );
		float maxW = b3MaxFloat( c1w * (float)wSign, c2w * (float)wSign );
		if ( isCapsule )
		{
			float eMax = b3MaxFloat(
				b3MaxFloat( b3VoxVecAxisQ( cap1StartA, wAxis ) * (float)wSign,
							b3VoxVecAxisQ( cap1EndA, wAxis ) * (float)wSign ),
				b3MaxFloat( b3VoxVecAxisQ( cap2StartA, wAxis ) * (float)wSign,
							b3VoxVecAxisQ( cap2EndA, wAxis ) * (float)wSign ) );
			maxW = b3MaxFloat( maxW, eMax );
		}

		for ( int w = lo[wAxis]; w <= hi[wAxis]; ++w )
		{
			float planeCoord = b3VoxVecAxisQ( data->origin, wAxis ) + (float)( w + ( wSign > 0 ? 1 : 0 ) ) * h;
			// Skip back-facing slices where the body starts and ends behind the exposed face.
			if ( maxW < planeCoord * (float)wSign )
			{
				continue;
			}

			for ( int vTile = lo[vAxis]; vTile <= hi[vAxis]; vTile += 32 )
			{
				int vEnd = b3MinInt( hi[vAxis], vTile + 31 );
				int vLen = vEnd - vTile + 1;
				for ( int uTile = lo[uAxis]; uTile <= hi[uAxis]; uTile += 32 )
				{
					int uEnd = b3MinInt( hi[uAxis], uTile + 31 );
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

							float u0 = b3VoxVecAxisQ( data->origin, uAxis ) + (float)( uTile + du0 ) * h;
							float u1 = b3VoxVecAxisQ( data->origin, uAxis ) + (float)( uTile + du0 + runLen ) * h;
							float v0 = b3VoxVecAxisQ( data->origin, vAxis ) + (float)( vTile + dv ) * h;
							float v1 = b3VoxVecAxisQ( data->origin, vAxis ) + (float)( vTile + dv1 ) * h;

							b3Vec3 quad[4] = { b3Vec3_zero, b3Vec3_zero, b3Vec3_zero, b3Vec3_zero };
							b3VoxSetVecAxisQ( &quad[0], wAxis, planeCoord ); b3VoxSetVecAxisQ( &quad[0], uAxis, u0 ); b3VoxSetVecAxisQ( &quad[0], vAxis, v0 );
							b3VoxSetVecAxisQ( &quad[1], wAxis, planeCoord ); b3VoxSetVecAxisQ( &quad[1], uAxis, u1 ); b3VoxSetVecAxisQ( &quad[1], vAxis, v0 );
							b3VoxSetVecAxisQ( &quad[2], wAxis, planeCoord ); b3VoxSetVecAxisQ( &quad[2], uAxis, u1 ); b3VoxSetVecAxisQ( &quad[2], vAxis, v1 );
							b3VoxSetVecAxisQ( &quad[3], wAxis, planeCoord ); b3VoxSetVecAxisQ( &quad[3], uAxis, u0 ); b3VoxSetVecAxisQ( &quad[3], vAxis, v1 );

							input.proxyA = (b3ShapeProxy){ quad, 4, 0.0f };
							input.proxyB = b3MakeShapeProxy( shapeB );
							b3TOIOutput out = b3TimeOfImpact( &input );

							if ( 0.0f < out.fraction && out.fraction < input.maxFraction )
							{
								// Reject phantom TOI hits against flat continuation edges (chunk/tile seams)
								// via the 1-cell halo so fast sliders never snag across adjacent chunks.
								b3Quat qAt = b3NLerp( sweepA->q1, sweepA->q2, out.fraction );
								b3Transform xfAt = {
									.p = b3Sub( b3Lerp( sweepA->c1, sweepA->c2, out.fraction ),
												b3RotateVector( qAt, sweepA->localCenter ) ),
									.q = qAt,
								};
								b3Vec3 lp = b3InvTransformPoint( xfAt, out.point );
								b3Vec3 ln = b3InvRotateVector( xfAt.q, out.normal );
								int uc0 = uTile + du0;
								int uc1 = uTile + du0 + runLen;
								int vc0 = vTile + dv;
								int vc1 = vTile + dv1;
								int hitC[3];
								hitC[wAxis] = w;
								hitC[uAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxisQ( lp, uAxis ) - b3VoxVecAxisQ( data->origin, uAxis ) ) * invH ), uc0, uc1 - 1 );
								hitC[vAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxisQ( lp, vAxis ) - b3VoxVecAxisQ( data->origin, vAxis ) ) * invH ), vc0, vc1 - 1 );
								int sVec[3] = { 0, 0, 0 };
								sVec[wAxis] = wSign;
								if ( b3VoxVecAxisQ( ln, uAxis ) > 1.0e-3f ) sVec[uAxis] = 1;
								else if ( b3VoxVecAxisQ( ln, uAxis ) < -1.0e-3f ) sVec[uAxis] = -1;
								if ( b3VoxVecAxisQ( ln, vAxis ) > 1.0e-3f ) sVec[vAxis] = 1;
								else if ( b3VoxVecAxisQ( ln, vAxis ) < -1.0e-3f ) sVec[vAxis] = -1;

								bool phantomSeam = false;
								uint8_t fmask = b3VoxelCellExposedMaskFast( data, hitC[0], hitC[1], hitC[2] );
								if ( !b3VoxelVoronoiActive( data, hitC[0], hitC[1], hitC[2], fmask, sVec[0], sVec[1], sVec[2] ) )
								{
									phantomSeam = true;
								}
								else if ( ( c2w - c1w ) * (float)wSign >= -1.0e-4f )
								{
									// Sliding parallel to face (not approaching plane): ignore seam edges whose neighbor continues flat.
									float lu = b3VoxVecAxisQ( lp, uAxis );
									float lv = b3VoxVecAxisQ( lp, vAxis );
									int nc[3] = { hitC[0], hitC[1], hitC[2] };
									int nfc[3] = { hitC[0], hitC[1], hitC[2] };
									nfc[wAxis] = w + wSign;
									if ( lu <= u0 + 1.0e-3f )
									{
										nc[uAxis] = uc0 - 1; nfc[uAxis] = uc0 - 1;
										if ( b3VoxelGetCellHalo( data, nc[0], nc[1], nc[2] ) && !b3VoxelGetCellHalo( data, nfc[0], nfc[1], nfc[2] ) ) phantomSeam = true;
									}
									if ( lu >= u1 - 1.0e-3f )
									{
										nc[uAxis] = uc1; nfc[uAxis] = uc1;
										if ( b3VoxelGetCellHalo( data, nc[0], nc[1], nc[2] ) && !b3VoxelGetCellHalo( data, nfc[0], nfc[1], nfc[2] ) ) phantomSeam = true;
									}
									if ( lv <= v0 + 1.0e-3f )
									{
										nc[uAxis] = hitC[uAxis]; nfc[uAxis] = hitC[uAxis];
										nc[vAxis] = vc0 - 1; nfc[vAxis] = vc0 - 1;
										if ( b3VoxelGetCellHalo( data, nc[0], nc[1], nc[2] ) && !b3VoxelGetCellHalo( data, nfc[0], nfc[1], nfc[2] ) ) phantomSeam = true;
									}
									if ( lv >= v1 - 1.0e-3f )
									{
										nc[uAxis] = hitC[uAxis]; nfc[uAxis] = hitC[uAxis];
										nc[vAxis] = vc1; nfc[vAxis] = vc1;
										if ( b3VoxelGetCellHalo( data, nc[0], nc[1], nc[2] ) && !b3VoxelGetCellHalo( data, nfc[0], nfc[1], nfc[2] ) ) phantomSeam = true;
									}
								}

								if ( !phantomSeam )
								{
									best = out;
									input.maxFraction = out.fraction;
								}
							}
							else if ( out.fraction == 0.0f )
							{
								// Inner-sphere fallback so fast weapons never tunnel 1-cell walls.
								// For capsules, probe both endpoints as well as centroid so a long
								// spear starting in tip touch still stops on its leading end.
								b3Vec3 probePts[3];
								b3Vec3 probeStartA[3] = { cap1StartA, c1A, cap2StartA };
								b3Vec3 probeEndA[3] = { cap1EndA, c2A, cap2EndA };
								int probeCount = 1;
								float probeRadius = fallbackRadius + B3_LINEAR_SLOP;
								if ( isCapsule )
								{
									probePts[0] = shapeB->capsule.center1;
									probePts[1] = localCentroidB;
									probePts[2] = shapeB->capsule.center2;
									probeCount = 3;
									probeRadius = b3MaxFloat( 0.5f * shapeB->capsule.radius, B3_LINEAR_SLOP );
								}
								else
								{
									probePts[0] = localCentroidB;
								}
								for ( int pi = 0; pi < probeCount; ++pi )
								{
									input.proxyB = (b3ShapeProxy){ &probePts[pi], 1, probeRadius };
									b3TOIOutput fbOut = b3TimeOfImpact( &input );
									if ( 0.0f < fbOut.fraction && fbOut.fraction < input.maxFraction )
									{
										b3Quat qAt = b3NLerp( sweepA->q1, sweepA->q2, fbOut.fraction );
										b3Transform xfAt = {
											.p = b3Sub( b3Lerp( sweepA->c1, sweepA->c2, fbOut.fraction ),
														b3RotateVector( qAt, sweepA->localCenter ) ),
											.q = qAt,
										};
										b3Vec3 lp = b3InvTransformPoint( xfAt, fbOut.point );
										b3Vec3 ln = b3InvRotateVector( xfAt.q, fbOut.normal );
										int hitC[3];
										hitC[wAxis] = w;
										hitC[uAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxisQ( lp, uAxis ) - b3VoxVecAxisQ( data->origin, uAxis ) ) * invH ),
																  uTile + du0, uTile + du0 + runLen - 1 );
										hitC[vAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxisQ( lp, vAxis ) - b3VoxVecAxisQ( data->origin, vAxis ) ) * invH ),
																  vTile + dv, vTile + dv1 - 1 );
										int sVec[3] = { 0, 0, 0 };
										sVec[wAxis] = wSign;
										if ( b3VoxVecAxisQ( ln, uAxis ) > 1.0e-3f ) sVec[uAxis] = 1;
										else if ( b3VoxVecAxisQ( ln, uAxis ) < -1.0e-3f ) sVec[uAxis] = -1;
										if ( b3VoxVecAxisQ( ln, vAxis ) > 1.0e-3f ) sVec[vAxis] = 1;
										else if ( b3VoxVecAxisQ( ln, vAxis ) < -1.0e-3f ) sVec[vAxis] = -1;
										uint8_t fmask = b3VoxelCellExposedMaskFast( data, hitC[0], hitC[1], hitC[2] );
										if ( b3VoxelVoronoiActive( data, hitC[0], hitC[1], hitC[2], fmask, sVec[0], sVec[1], sVec[2] ) )
										{
											best = fbOut;
											best.usedFallback = true;
											input.maxFraction = fbOut.fraction;
										}
									}
									else if ( fbOut.fraction == 0.0f && isCapsule )
									{
										// Thin capsules (r <= B3_LINEAR_SLOP) or tips starting within
										// 0.25 * B3_LINEAR_SLOP hit b3TimeOfImpact's target floor at t=0.
										// Run an exact zero-radius endpoint plane crossing against this quad.
										float d1 = ( b3VoxVecAxisQ( probeStartA[pi], wAxis ) - planeCoord ) * (float)wSign;
										float d2 = ( b3VoxVecAxisQ( probeEndA[pi], wAxis ) - planeCoord ) * (float)wSign;
										float rCap = shapeB->capsule.radius;
										bool skinStop = ( d1 > rCap + 1.0e-5f );
										float stopOffset = skinStop ? rCap : 0.0f;
										if ( d1 > stopOffset && d2 <= stopOffset && ( d1 - d2 ) > 1.0e-7f )
										{
											float tCross = ( d1 - stopOffset ) / ( d1 - d2 );
											if ( 0.0f < tCross && tCross < input.maxFraction )
											{
												b3Vec3 lp = b3Lerp( probeStartA[pi], probeEndA[pi], tCross );
												b3Vec3 pQuad = lp;
												b3VoxSetVecAxisQ( &pQuad, wAxis, planeCoord );
												float pu = b3VoxVecAxisQ( pQuad, uAxis );
												float pv = b3VoxVecAxisQ( pQuad, vAxis );
												if ( pu >= u0 && pu <= u1 && pv >= v0 && pv <= v1 )
												{
													int hitC[3];
													hitC[wAxis] = w;
													hitC[uAxis] = b3ClampInt( (int)floorf( ( pu - b3VoxVecAxisQ( data->origin, uAxis ) ) * invH ),
																			  uTile + du0, uTile + du0 + runLen - 1 );
													hitC[vAxis] = b3ClampInt( (int)floorf( ( pv - b3VoxVecAxisQ( data->origin, vAxis ) ) * invH ),
																			  vTile + dv, vTile + dv1 - 1 );
													int sVec[3] = { 0, 0, 0 };
													sVec[wAxis] = wSign;
													uint8_t fmask = b3VoxelCellExposedMaskFast( data, hitC[0], hitC[1], hitC[2] );
													if ( b3VoxelVoronoiActive( data, hitC[0], hitC[1], hitC[2], fmask, sVec[0], sVec[1], sVec[2] ) )
													{
														b3Quat qAt = b3NLerp( sweepA->q1, sweepA->q2, tCross );
														b3Transform xfAt = {
															.p = b3Sub( b3Lerp( sweepA->c1, sweepA->c2, tCross ),
																		b3RotateVector( qAt, sweepA->localCenter ) ),
															.q = qAt,
														};
														best = (b3TOIOutput){ 0 };
														best.state = b3_toiStateHit;
														best.fraction = tCross;
														best.point = b3TransformPoint( xfAt, pQuad );
														best.normal = b3RotateVector( xfAt.q, b3_voxelFaceNormals[d] );
														best.usedFallback = true;
														input.maxFraction = tCross;
													}
												}
											}
										}
									}
								}
							}
						}
					}
				}
			}
		}
	}

	return best;
}
