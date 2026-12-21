// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "box3d/box3d.h"
#include "box3d/collision.h"
#include "box3d/constants.h"
#include "box3d/math_functions.h"
#include "body.h"
#include "contact.h"
#include "physics_world.h"
#include "recording.h"
#include "shape.h"
#include "test_macros.h"
#include "voxel.h"
#include "voxel_internal.h"
#include "arena_allocator.h"
#include "world_snapshot.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t VoxelRand( uint32_t* state )
{
	uint32_t x = *state;
	x ^= x << 13;
	x ^= x >> 17;
	x ^= x << 5;
	*state = x;
	return x;
}

static float VoxelRandFloat( uint32_t* state, float lo, float hi )
{
	float t = (float)( VoxelRand( state ) & 0x00FFFFFFu ) / (float)0x01000000u;
	return lo + ( hi - lo ) * t;
}

static int TestBrickPoolAndHalo( void )
{
	b3VoxelDef def = b3DefaultVoxelDef();
	def.cellSize = 0.1f;
	def.cellCountX = 16;
	def.cellCountY = 16;
	def.cellCountZ = 16;

	b3VoxelData* v = b3CreateVoxelData( &def );
	ENSURE( v != NULL );
	ENSURE( v->solidCellCount == 0 );
	ENSURE( v->brickPoolCount == 2 );

	b3MassData emptyMass = b3ComputeVoxelMass( v, 1.0f );
	ENSURE( emptyMass.mass == 0.0f );
	b3AABB emptyAABB = b3ComputeVoxelAABB( v, b3Transform_identity );
	ENSURE( emptyAABB.lowerBound.x == 0.0f && emptyAABB.upperBound.x == 0.0f );

	// Full fill uses BRICK_FULL sentinel (0 mixed bricks allocated).
	b3VoxelData_FillBox( v, 0, 0, 0, 16, 16, 16, true );
	ENSURE( v->solidCellCount == 16 * 16 * 16 );
	ENSURE( v->brickPoolCount == 2 );

	// Dig one cell -> allocates 1 mixed brick; re-fill -> collapses to FULL and recycles.
	b3VoxelEdit e = { 3, 4, 5, 0, 0 };
	b3VoxelData_SetCells( v, &e, 1 );
	ENSURE( v->solidCellCount == 16 * 16 * 16 - 1 );
	ENSURE( v->brickPoolCount == 3 );
	ENSURE( b3VoxelData_GetExposedFaces( v, 2, 4, 5 ) == 0x01u ); // +X exposed
	ENSURE( b3VoxelData_GetExposedFaces( v, 4, 4, 5 ) == 0x02u ); // -X exposed
	ENSURE( b3VoxelData_GetExposedFaces( v, 3, 3, 5 ) == 0x04u ); // +Y exposed
	ENSURE( b3VoxelData_GetExposedFaces( v, 3, 5, 5 ) == 0x08u ); // -Y exposed
	ENSURE( b3VoxelData_GetExposedFaces( v, 3, 4, 4 ) == 0x10u ); // +Z exposed
	ENSURE( b3VoxelData_GetExposedFaces( v, 3, 4, 6 ) == 0x20u ); // -Z exposed

	e.solid = 1;
	b3VoxelData_SetCells( v, &e, 1 );
	ENSURE( v->solidCellCount == 16 * 16 * 16 );
	ENSURE( v->freeBrickHead != 0 );
	int capAfterFirst = v->brickPoolCount;

	// Repeated dig/refill must recycle free list without growing pool.
	for ( int i = 0; i < 64; ++i )
	{
		e.solid = 0;
		b3VoxelData_SetCells( v, &e, 1 );
		e.solid = 1;
		b3VoxelData_SetCells( v, &e, 1 );
	}
	ENSURE( v->brickPoolCount == capAfterFirst );

	// Halo edit at x = -1 and x = 16 must hide boundary faces without changing solidCellCount.
	b3VoxelData_FillBox( v, 0, 0, 0, 16, 16, 16, false );
	ENSURE( v->solidCellCount == 0 );
	b3VoxelEdit hEdits[3] = {
		{ 0, 5, 5, 1, 0 },
		{ -1, 5, 5, 1, 0 },
		{ 15, 5, 5, 1, 0 },
	};
	b3VoxelData_SetCells( v, hEdits, 3 );
	ENSURE( v->solidCellCount == 2 );
	ENSURE( b3VoxelData_GetCell( v, -1, 5, 5 ) == true );
	ENSURE( ( b3VoxelData_GetExposedFaces( v, 0, 5, 5 ) & 0x02u ) == 0u ); // -X shielded by halo
	ENSURE( ( b3VoxelData_GetExposedFaces( v, 15, 5, 5 ) & 0x01u ) != 0u ); // +X exposed
	b3VoxelEdit haloPos = { 16, 5, 5, 1, 0 };
	b3VoxelData_SetCells( v, &haloPos, 1 );
	ENSURE( v->solidCellCount == 2 );
	ENSURE( ( b3VoxelData_GetExposedFaces( v, 15, 5, 5 ) & 0x01u ) == 0u ); // +X shielded by halo

	// Pack / unpack roundtrip & invalid input rejection.
	for ( int fc = 0; fc < 8; ++fc )
	{
		int32_t packed = b3PackVoxelHit( v, 15, 7, 11, fc );
		ENSURE( packed >= 0 );
		int ox = -1, oy = -1, oz = -1, ofc = -1;
		ENSURE( b3UnpackVoxelHit( v, packed, &ox, &oy, &oz, &ofc ) );
		ENSURE( ox == 15 && oy == 7 && oz == 11 && ofc == fc );
	}
	ENSURE( b3PackVoxelHit( v, 16, 0, 0, 0 ) == -1 );
	ENSURE( b3PackVoxelHit( v, 0, 0, 0, 8 ) == -1 );
	ENSURE( b3UnpackVoxelHit( v, -1, NULL, NULL, NULL, NULL ) == false );

	// Odd non-multiple-of-8 dimensions (5x5x5 worn-cell size).
	b3VoxelDef oddDef = b3DefaultVoxelDef();
	oddDef.cellSize = 0.02f;
	oddDef.cellCountX = 5;
	oddDef.cellCountY = 5;
	oddDef.cellCountZ = 5;
	b3VoxelData* odd = b3CreateVoxelData( &oddDef );
	ENSURE( odd != NULL );
	b3VoxelData_FillBox( odd, 0, 0, 0, 5, 5, 5, true );
	ENSURE( odd->solidCellCount == 125 );
	b3MassData oddMass = b3ComputeVoxelMass( odd, 1000.0f );
	float expectedMass = 1000.0f * ( 0.1f * 0.1f * 0.1f );
	ENSURE_SMALL( oddMass.mass - expectedMass, 1.0e-5f );
	ENSURE_SMALL( oddMass.center.x - 0.05f, 1.0e-5f );
	ENSURE_SMALL( oddMass.center.y - 0.05f, 1.0e-5f );
	ENSURE_SMALL( oddMass.center.z - 0.05f, 1.0e-5f );
	float expectedI = expectedMass * ( 0.01f + 0.01f ) / 12.0f;
	ENSURE_SMALL( oddMass.inertia.cx.x - expectedI, 1.0e-6f );
	ENSURE_SMALL( oddMass.inertia.cy.y - expectedI, 1.0e-6f );
	ENSURE_SMALL( oddMass.inertia.cz.z - expectedI, 1.0e-6f );
	ENSURE_SMALL( oddMass.inertia.cy.x, 1.0e-6f );

	b3VoxelData* clone = b3CloneVoxelData( odd );
	ENSURE( clone != NULL && clone->solidCellCount == 125 );
	b3VoxelEdit rm = { 0, 0, 0, 0, 0 };
	b3VoxelData_SetCells( clone, &rm, 1 );
	ENSURE( clone->solidCellCount == 124 && odd->solidCellCount == 125 );

	b3DestroyVoxelData( clone );
	b3DestroyVoxelData( odd );
	b3DestroyVoxelData( v );
	b3DestroyVoxelData( NULL );
	return 0;
}

static int TestSeamSliding( void )
{
	const float speeds[3] = { 2.0f, 8.0f, 20.0f };
	for ( int shapeKind = 0; shapeKind < 3; ++shapeKind )
	{
		for ( int si = 0; si < 3; ++si )
		{
			b3WorldDef wdef = b3DefaultWorldDef();
			wdef.gravity = (b3Vec3){ 0.0f, -9.81f, 0.0f };
			b3WorldId world = b3CreateWorld( &wdef );

			// Two adjacent 64x16x16 voxel chunks with synchronized 1-cell cross-chunk halo.
			b3VoxelDef vdef = b3DefaultVoxelDef();
			vdef.cellSize = 0.1f;
			vdef.cellCountX = 64;
			vdef.cellCountY = 16;
			vdef.cellCountZ = 16;

			b3VoxelData* leftData = b3CreateVoxelData( &vdef );
			b3VoxelData* rightData = b3CreateVoxelData( &vdef );
			b3VoxelData_FillBox( leftData, 0, 0, 0, 64, 8, 16, true );
			b3VoxelData_FillBox( leftData, 64, 0, 0, 65, 8, 16, true ); // +X halo matches rightData
			b3VoxelData_FillBox( rightData, 0, 0, 0, 64, 8, 16, true );
			b3VoxelData_FillBox( rightData, -1, 0, 0, 0, 8, 16, true ); // -X halo matches leftData

			b3BodyDef sb = b3DefaultBodyDef();
			sb.type = b3_staticBody;
			sb.position = (b3Pos){ 0.0, 0.0, 0.0 };
			b3BodyId bl = b3CreateBody( world, &sb );
			sb.position = (b3Pos){ 6.4, 0.0, 0.0 };
			b3BodyId br = b3CreateBody( world, &sb );

			b3ShapeDef sd = b3DefaultShapeDef();
			sd.baseMaterial.friction = 0.0f;
			sd.baseMaterial.restitution = 0.0f;
			b3CreateVoxelShape( bl, &sd, leftData );
			b3CreateVoxelShape( br, &sd, rightData );
			// Release caller references early to prove atomic refcount keeps shapes alive cleanly.
			b3DestroyVoxelData( leftData );
			b3DestroyVoxelData( rightData );

			b3BodyDef db = b3DefaultBodyDef();
			db.type = b3_dynamicBody;
			db.fixedRotation = true;
			db.position = (b3Pos){ 0.5, 0.8 + 0.25, 0.8 };
			db.linearVelocity = (b3Vec3){ speeds[si], 0.0f, 0.0f };
			b3BodyId slider = b3CreateBody( world, &db );
			if ( shapeKind == 0 )
			{
				b3BoxHull box = b3MakeBoxHull( 0.25f, 0.25f, 0.25f );
				b3CreateHullShape( slider, &sd, &box.base );
			}
			else if ( shapeKind == 1 )
			{
				b3Sphere sp = { b3Vec3_zero, 0.25f };
				b3CreateSphereShape( slider, &sd, &sp );
			}
			else
			{
				b3Capsule cap = { { -0.2f, 0.0f, 0.0f }, { 0.2f, 0.0f, 0.0f }, 0.25f };
				b3CreateCapsuleShape( slider, &sd, &cap );
			}

			// Settle 10 steps then track max |vy| crossing brick seams (0.8, 1.6, ...) and chunk seam (6.4).
			for ( int i = 0; i < 10; ++i )
			{
				b3World_Step( world, 1.0f / 60.0f, 4 );
			}
			b3Body_SetLinearVelocity( slider, (b3Vec3){ speeds[si], 0.0f, 0.0f } );

			float maxVy = 0.0f;
			int badStep = -1;
			double badX = 0.0, badY = 0.0;
			float signedVy = 0.0f;
			for ( int i = 0; i < 600; ++i )
			{
				b3World_Step( world, 1.0f / 60.0f, 4 );
				b3Vec3 v = b3Body_GetLinearVelocity( slider );
				float ay = b3AbsFloat( v.y );
				if ( ay > maxVy )
				{
					maxVy = ay;
					signedVy = v.y;
					badStep = i;
					b3Pos p = b3Body_GetPosition( slider );
					badX = p.x;
					badY = p.y;
				}
				if ( b3Body_GetPosition( slider ).x > 11.5 )
				{
					break;
				}
			}

			b3DestroyWorld( world );
			if ( maxVy > 1.0e-4f )
			{
				printf( "  seam bounce shape=%d speed=%.1f step=%d x=%.4f y=%.4f vy=%g\n",
						shapeKind, speeds[si], badStep, badX, badY, signedVy );
				return 1;
			}
		}
	}
	return 0;
}

static int TestRestingPileSleep( void )
{
	b3WorldDef wdef = b3DefaultWorldDef();
	wdef.gravity = (b3Vec3){ 0.0f, -9.81f, 0.0f };
	b3WorldId world = b3CreateWorld( &wdef );

	b3VoxelDef vdef = b3DefaultVoxelDef();
	vdef.cellSize = 0.1f;
	vdef.cellCountX = 64;
	vdef.cellCountY = 16;
	vdef.cellCountZ = 64;
	b3VoxelData* floorData = b3CreateVoxelData( &vdef );
	b3VoxelData_FillBox( floorData, 0, 0, 0, 64, 8, 64, true );

	b3BodyDef sb = b3DefaultBodyDef();
	sb.type = b3_staticBody;
	b3BodyId ground = b3CreateBody( world, &sb );
	b3ShapeDef sd = b3DefaultShapeDef();
	sd.baseMaterial.friction = 0.6f;
	b3CreateVoxelShape( ground, &sd, floorData );
	b3DestroyVoxelData( floorData );

	b3BoxHull box = b3MakeBoxHull( 0.18f, 0.18f, 0.18f );
	b3ShapeDef bsd = b3DefaultShapeDef();
	bsd.density = 1.0f;
	bsd.baseMaterial.friction = 0.6f;
	bsd.baseMaterial.restitution = 0.0f;

	uint32_t rng = 0x12345678u;
	b3BodyId bodies[400];
	for ( int i = 0; i < 400; ++i )
	{
		int gx = i % 10;
		int gz = ( i / 10 ) % 10;
		int gy = i / 100;
		b3BodyDef db = b3DefaultBodyDef();
		db.type = b3_dynamicBody;
		db.position = (b3Pos){ 1.2 + gx * 0.44 + VoxelRandFloat( &rng, -0.02f, 0.02f ),
							   1.1 + gy * 0.48,
							   1.2 + gz * 0.44 + VoxelRandFloat( &rng, -0.02f, 0.02f ) };
		db.rotation = b3MakeQuatFromAxisAngle( (b3Vec3){ 0.0f, 1.0f, 0.0f }, VoxelRandFloat( &rng, -0.5f, 0.5f ) );
		bodies[i] = b3CreateBody( world, &db );
		b3CreateHullShape( bodies[i], &bsd, &box.base );
	}

	for ( int step = 0; step < 3600; ++step )
	{
		b3World_Step( world, 1.0f / 60.0f, 4 );
	}

	int awake = 0;
	for ( int i = 0; i < 400; ++i )
	{
		if ( b3Body_IsAwake( bodies[i] ) )
		{
			awake++;
		}
	}
	b3DestroyWorld( world );
	if ( awake != 0 )
	{
		printf( "  resting pile awake=%d/400 after 60s\n", awake );
		return 1;
	}
	return 0;
}

static int TestManifoldCapAndInterior( void )
{
	b3WorldDef wdef = b3DefaultWorldDef();
	b3WorldId world = b3CreateWorld( &wdef );

	// Carve a tight stepped pocket producing >8 candidate face/edge planes around a box.
	b3VoxelDef vdef = b3DefaultVoxelDef();
	vdef.cellSize = 0.1f;
	vdef.cellCountX = 24;
	vdef.cellCountY = 24;
	vdef.cellCountZ = 24;
	b3VoxelData* data = b3CreateVoxelData( &vdef );
	b3VoxelData_FillBox( data, 0, 0, 0, 24, 24, 24, true );
	b3VoxelData_FillBox( data, 9, 9, 9, 15, 24, 15, false );
	b3VoxelData_FillBox( data, 10, 8, 10, 14, 9, 14, false );

	// Test interior t=0 raycast, overlap, and shape cast inside BRICK_FULL (cell 2,2,2).
	b3RayCastInput rayIn = { { 0.25f, 0.25f, 0.25f }, { 5.0f, 0.0f, 0.0f }, 1.0f };
	b3CastOutput rOut = b3RayCastVoxel( data, &rayIn );
	ENSURE( rOut.hit && rOut.fraction == 0.0f );
	int rx, ry, rz, rfc;
	ENSURE( b3UnpackVoxelHit( data, rOut.triangleIndex, &rx, &ry, &rz, &rfc ) );
	ENSURE( rx == 2 && ry == 2 && rz == 2 && rfc == 7 );

	b3Vec3 pt = { 0.25f, 0.25f, 0.25f };
	b3ShapeProxy spProxy = { &pt, 1, 0.05f };
	ENSURE( b3OverlapVoxel( data, b3Transform_identity, &spProxy ) == true );

	b3ShapeCastInput scIn = { spProxy, { 1.0f, 0.0f, 0.0f }, 1.0f, false };
	b3CastOutput scOut = b3ShapeCastVoxel( data, &scIn );
	ENSURE( scOut.hit && scOut.fraction == 0.0f );

	// Test ray hitting exterior surface from air.
	b3RayCastInput extRay = { { 1.2f, 2.8f, 1.2f }, { 0.0f, -3.0f, 0.0f }, 1.0f };
	b3CastOutput extOut = b3RayCastVoxel( data, &extRay );
	ENSURE( extOut.hit );
	ENSURE_SMALL( extOut.point.y - 0.8f, 1.0e-3f );
	ENSURE_SMALL( extOut.normal.y - 1.0f, 1.0e-3f );

	// Drop a box into the stepped pocket and a sphere buried in solid rock.
	b3BodyDef sb = b3DefaultBodyDef();
	sb.type = b3_staticBody;
	b3BodyId ground = b3CreateBody( world, &sb );
	b3ShapeDef sd = b3DefaultShapeDef();
	b3CreateVoxelShape( ground, &sd, data );

	b3BodyDef db = b3DefaultBodyDef();
	db.type = b3_dynamicBody;
	db.position = (b3Pos){ 1.2, 1.25, 1.2 };
	db.rotation = b3MakeQuatFromAxisAngle( b3Normalize( (b3Vec3){ 1.0f, 1.0f, 1.0f } ), 0.7f );
	b3BodyId pocketBox = b3CreateBody( world, &db );
	b3BoxHull box = b3MakeBoxHull( 0.28f, 0.28f, 0.28f );
	b3CreateHullShape( pocketBox, &sd, &box.base );

	// Buried sphere at (0.35, 2.25, 0.35) near top surface (y=2.4) must eject upward.
	db.position = (b3Pos){ 0.35, 2.25, 0.35 };
	db.rotation = b3Quat_identity;
	b3BodyId buried = b3CreateBody( world, &db );
	b3Sphere sp = { b3Vec3_zero, 0.1f };
	b3CreateSphereShape( buried, &sd, &sp );

	for ( int i = 0; i < 60; ++i )
	{
		b3World_Step( world, 1.0f / 60.0f, 4 );
	}
	ENSURE( b3Body_GetPosition( buried ).y >= 2.35 );

	b3DestroyVoxelData( data );
	b3DestroyWorld( world );
	return 0;
}

static int TestSetCellsSelectiveWakeAndCOW( void )
{
	b3WorldDef wdef = b3DefaultWorldDef();
	b3WorldId world = b3CreateWorld( &wdef );

	b3VoxelDef vdef = b3DefaultVoxelDef();
	vdef.cellSize = 0.1f;
	vdef.cellCountX = 64;
	vdef.cellCountY = 16;
	vdef.cellCountZ = 64;
	b3VoxelData* shared = b3CreateVoxelData( &vdef );
	b3VoxelData_FillBox( shared, 0, 0, 0, 64, 8, 64, true );

	b3BodyDef sb = b3DefaultBodyDef();
	sb.type = b3_staticBody;
	b3BodyId g1 = b3CreateBody( world, &sb );
	sb.position = (b3Pos){ 20.0, 0.0, 0.0 };
	b3BodyId g2 = b3CreateBody( world, &sb );

	b3ShapeDef sd = b3DefaultShapeDef();
	b3ShapeId s1 = b3CreateVoxelShape( g1, &sd, shared );
	b3ShapeId s2 = b3CreateVoxelShape( g2, &sd, shared ); // shares data initially (shapeCount == 2)
	b3DestroyVoxelData( shared );

	// Box A at x=1.0, Box B distant at x=4.5 on the same 64^3 chunk.
	b3BoxHull box = b3MakeBoxHull( 0.2f, 0.2f, 0.2f );
	b3BodyDef db = b3DefaultBodyDef();
	db.type = b3_dynamicBody;
	db.position = (b3Pos){ 1.0, 1.0, 1.0 };
	b3BodyId boxNear = b3CreateBody( world, &db );
	b3CreateHullShape( boxNear, &sd, &box.base );

	db.position = (b3Pos){ 4.5, 1.0, 4.5 };
	b3BodyId boxFar = b3CreateBody( world, &db );
	b3CreateHullShape( boxFar, &sd, &box.base );

	for ( int i = 0; i < 240; ++i )
	{
		b3World_Step( world, 1.0f / 60.0f, 4 );
	}
	ENSURE( !b3Body_IsAwake( boxNear ) );
	ENSURE( !b3Body_IsAwake( boxFar ) );

	// Dig directly under boxNear: COW detaches s1 from s2, wakes boxNear, keeps boxFar asleep!
	b3VoxelEdit dig[25];
	int n = 0;
	for ( int x = 8; x <= 12; ++x )
	{
		for ( int z = 8; z <= 12; ++z )
		{
			dig[n++] = (b3VoxelEdit){ (int16_t)x, 7, (int16_t)z, 0, 0 };
		}
	}
	int beforeS2 = b3Shape_GetVoxelData( s2 )->solidCellCount;
	ENSURE( b3VoxelShape_SetCells( s1, dig, n, false ) );
	ENSURE( b3Shape_GetVoxelData( s1 )->solidCellCount == beforeS2 - n );
	ENSURE( b3Shape_GetVoxelData( s2 )->solidCellCount == beforeS2 ); // COW protected s2!
	ENSURE( b3Body_IsAwake( boxNear ) );
	ENSURE( !b3Body_IsAwake( boxFar ) );

	for ( int i = 0; i < 30; ++i )
	{
		b3World_Step( world, 1.0f / 60.0f, 4 );
	}
	ENSURE( b3Body_GetPosition( boxNear ).y < 0.95 );
	ENSURE( !b3Body_IsAwake( boxFar ) );

	// Caller-retained reference via b3ShareVoxelData also triggers COW on SetCells (refCount == 2, shapeCount == 1).
	b3VoxelData* cached = b3CreateVoxelData( &vdef );
	b3VoxelData_FillBox( cached, 0, 0, 0, 8, 4, 8, true );
	ENSURE( !b3VoxelData_IsShared( cached ) );
	b3VoxelData* sharedHandle = b3ShareVoxelData( cached );
	ENSURE( sharedHandle == cached && b3VoxelData_IsShared( cached ) );
	b3BodyId g3 = b3CreateBody( world, &sb );
	b3ShapeId s3 = b3CreateVoxelShape( g3, &sd, sharedHandle );
	b3DestroyVoxelData( sharedHandle );
	int cachedBefore = cached->solidCellCount;
	b3VoxelEdit single = { 0, 3, 0, 0, 0 };
	ENSURE( b3VoxelShape_SetCells( s3, &single, 1, false ) );
	ENSURE( cached->solidCellCount == cachedBefore );
	ENSURE( b3Shape_GetVoxelData( s3 )->solidCellCount == cachedBefore - 1 );
	ENSURE( !b3VoxelData_IsShared( cached ) );
	b3DestroyVoxelData( cached );

	b3DestroyWorld( world );
	return 0;
}

typedef struct MoverCollect
{
	int count;
} MoverCollect;

static bool CollectPlaneCb( b3ShapeId shapeId, const b3PlaneResult* results, int count, void* context )
{
	MAYBE_UNUSED( shapeId );
	MAYBE_UNUSED( results );
	MoverCollect* mc = (MoverCollect*)context;
	mc->count += count;
	return true;
}

static bool RejectAllPreSolve( b3ShapeId shapeIdA, b3ShapeId shapeIdB, b3Pos point, b3Vec3 normal, void* context )
{
	MAYBE_UNUSED( shapeIdA );
	MAYBE_UNUSED( shapeIdB );
	MAYBE_UNUSED( point );
	MAYBE_UNUSED( normal );
	int* calls = (int*)context;
	( *calls )++;
	return false;
}

static int TestMoverPreSolveAndDynamic( void )
{
	b3WorldDef wdef = b3DefaultWorldDef();
	b3WorldId world = b3CreateWorld( &wdef );

	b3VoxelDef vdef = b3DefaultVoxelDef();
	vdef.cellSize = 0.1f;
	vdef.cellCountX = 32;
	vdef.cellCountY = 16;
	vdef.cellCountZ = 32;
	b3VoxelData* groundData = b3CreateVoxelData( &vdef );
	b3VoxelData_FillBox( groundData, 0, 0, 0, 32, 8, 32, true );

	b3BodyDef sb = b3DefaultBodyDef();
	sb.type = b3_staticBody;
	b3BodyId ground = b3CreateBody( world, &sb );
	b3ShapeDef sd = b3DefaultShapeDef();
	b3CreateVoxelShape( ground, &sd, groundData );
	b3DestroyVoxelData( groundData );

	// Mover on flat voxel floor must emit coalesced planes (<= 4 planes).
	b3Capsule mover = { { 1.6f, 1.0f, 1.6f }, { 1.6f, 1.8f, 1.6f }, 0.3f };
	MoverCollect mc = { 0 };
	b3World_CollideMoverAbove( world, b3Pos_zero, &mover, 0.7f, b3DefaultQueryFilter(), CollectPlaneCb, &mc );
	ENSURE( mc.count >= 1 && mc.count <= 4 );

	// preSolveFcn returning false disables voxel contact so sphere falls straight through.
	int preSolveCalls = 0;
	b3World_SetPreSolveCallback( world, RejectAllPreSolve, &preSolveCalls );
	b3BodyDef db = b3DefaultBodyDef();
	db.type = b3_dynamicBody;
	db.position = (b3Pos){ 1.0, 0.95, 1.0 };
	b3BodyId ghostBall = b3CreateBody( world, &db );
	b3ShapeDef gsd = b3DefaultShapeDef();
	gsd.enablePreSolveEvents = true;
	b3Sphere sp = { b3Vec3_zero, 0.25f };
	b3CreateSphereShape( ghostBall, &gsd, &sp );
	for ( int i = 0; i < 60; ++i )
	{
		b3World_Step( world, 1.0f / 60.0f, 4 );
	}
	ENSURE( preSolveCalls > 0 );
	ENSURE( b3Body_GetPosition( ghostBall ).y < 0.0 );

	// Dynamic voxel body vs static voxel floor + live cut mass update.
	b3World_SetPreSolveCallback( world, NULL, NULL );
	b3VoxelDef logDef = b3DefaultVoxelDef();
	logDef.cellSize = 0.1f;
	logDef.cellCountX = 8;
	logDef.cellCountY = 4;
	logDef.cellCountZ = 4;
	b3VoxelData* logData = b3CreateVoxelData( &logDef );
	b3VoxelData_FillBox( logData, 0, 0, 0, 8, 4, 4, true );

	db.position = (b3Pos){ 1.6, 1.3, 1.6 };
	b3BodyId dynLog = b3CreateBody( world, &db );
	b3ShapeDef lsd = b3DefaultShapeDef();
	lsd.density = 500.0f;
	b3ShapeId logShape = b3CreateVoxelShape( dynLog, &lsd, logData );
	b3DestroyVoxelData( logData );

	float m0 = b3Body_GetMass( dynLog );
	ENSURE( m0 > 0.0f );
	for ( int i = 0; i < 90; ++i )
	{
		b3World_Step( world, 1.0f / 60.0f, 4 );
	}
	// Must settle on top of y=0.8 floor rather than falling through.
	ENSURE( b3Body_GetPosition( dynLog ).y >= 0.75 );

	b3VoxelEdit cut[4] = { { 0, 0, 0, 0, 0 }, { 0, 1, 0, 0, 0 }, { 0, 2, 0, 0, 0 }, { 0, 3, 0, 0, 0 } };
	ENSURE( b3VoxelShape_SetCells( logShape, cut, 4, true ) );
	float m1 = b3Body_GetMass( dynLog );
	ENSURE( m1 < m0 );

	// Dynamic voxel vs baked static compound shape.
	b3BoxHull cbox = b3MakeBoxHull( 0.5f, 0.1f, 0.5f );
	b3CompoundHullDef ch = {
		.hull = &cbox.base,
		.transform = { { 0.0f, 0.1f, 0.0f }, b3Quat_identity },
		.material = b3DefaultSurfaceMaterial(),
	};
	b3CompoundDef cdef = { .hulls = &ch, .hullCount = 1 };
	b3CompoundData* comp = b3CreateCompound( &cdef );
	b3BodyDef cb = b3DefaultBodyDef();
	cb.position = (b3Pos){ 10.0, 0.0, 0.0 };
	b3BodyId compBody = b3CreateBody( world, &cb );
	b3ShapeDef csd = b3DefaultShapeDef();
	b3CreateBakedCompoundShape( compBody, &csd, comp );

	b3VoxelData* log2 = b3CreateVoxelData( &logDef );
	b3VoxelData_FillBox( log2, 0, 0, 0, 8, 4, 4, true );
	b3BodyDef db2 = b3DefaultBodyDef();
	db2.type = b3_dynamicBody;
	db2.position = (b3Pos){ 9.6, 0.6, -0.2 };
	b3BodyId compLog = b3CreateBody( world, &db2 );
	b3CreateVoxelShape( compLog, &lsd, log2 );
	b3DestroyVoxelData( log2 );
	for ( int i = 0; i < 60; ++i )
	{
		b3World_Step( world, 1.0f / 60.0f, 4 );
	}
	ENSURE( b3Body_GetPosition( compLog ).y >= 0.15 );
	b3DestroyCompound( comp );

	// Thin 1-cell wall CCD anti-tunnel check at 35 m/s.
	b3VoxelDef wallDef = b3DefaultVoxelDef();
	wallDef.cellSize = 0.1f;
	wallDef.cellCountX = 8;
	wallDef.cellCountY = 16;
	wallDef.cellCountZ = 16;
	b3VoxelData* wallData = b3CreateVoxelData( &wallDef );
	b3VoxelData_FillBox( wallData, 4, 0, 0, 5, 16, 16, true );
	b3BodyDef wb = b3DefaultBodyDef();
	wb.position = (b3Pos){ 20.0, 0.0, 0.0 };
	b3BodyId wallBody = b3CreateBody( world, &wb );
	b3CreateVoxelShape( wallBody, &sd, wallData );
	b3DestroyVoxelData( wallData );

	b3BodyDef fdb = b3DefaultBodyDef();
	fdb.type = b3_dynamicBody;
	fdb.isBullet = true;
	fdb.gravityScale = 0.0f;
	fdb.position = (b3Pos){ 19.8, 0.8, 0.8 };
	fdb.linearVelocity = (b3Vec3){ 35.0f, 0.0f, 0.0f };
	b3BodyId bullet = b3CreateBody( world, &fdb );
	b3Sphere bsp = { b3Vec3_zero, 0.08f };
	b3CreateSphereShape( bullet, &sd, &bsp );
	for ( int i = 0; i < 10; ++i )
	{
		b3World_Step( world, 1.0f / 60.0f, 4 );
	}
	ENSURE( b3Body_GetPosition( bullet ).x <= 20.41 );

	// Snapshot roundtrip check on a voxel-only world (static + dynamic b3_voxelShape + sphere).
	{
		b3WorldId sw1 = b3CreateWorld( &wdef );
		b3VoxelData* svData = b3CreateVoxelData( &vdef );
		b3VoxelData_FillBox( svData, 0, 0, 0, 32, 8, 32, true );
		b3BodyDef sbd = b3DefaultBodyDef();
		b3BodyId sg = b3CreateBody( sw1, &sbd );
		b3CreateVoxelShape( sg, &sd, svData );
		b3DestroyVoxelData( svData );

		b3VoxelData* dvData = b3CreateVoxelData( &logDef );
		b3VoxelData_FillBox( dvData, 0, 0, 0, 8, 4, 4, true );
		b3BodyDef dbd = b3DefaultBodyDef();
		dbd.type = b3_dynamicBody;
		dbd.position = (b3Pos){ 1.6, 1.3, 1.6 };
		b3BodyId sdyn = b3CreateBody( sw1, &dbd );
		b3CreateVoxelShape( sdyn, &lsd, dvData );
		b3DestroyVoxelData( dvData );

		b3BodyDef spbd = b3DefaultBodyDef();
		spbd.type = b3_dynamicBody;
		spbd.position = (b3Pos){ 2.2, 1.2, 1.6 };
		b3BodyId sball = b3CreateBody( sw1, &spbd );
		b3CreateSphereShape( sball, &sd, &sp );

		for ( int i = 0; i < 30; ++i )
		{
			b3World_Step( sw1, 1.0f / 60.0f, 4 );
		}
		uint64_t hashBefore = b3HashWorldState( b3GetUnlockedWorldFromId( sw1 ) );

		b3World* rawWorld = b3GetUnlockedWorldFromId( sw1 );
		b3Recording rec = { 0 };
		b3RecBuffer buf = { 0 };
		buf.countOnly = true;
		int snapBytes = b3SerializeWorld( rawWorld, &buf, &rec );
		ENSURE( snapBytes > 0 );
		buf.countOnly = false;
		buf.size = 0;
		buf.capacity = snapBytes;
		buf.data = (uint8_t*)malloc( (size_t)snapBytes );
		b3SerializeWorld( rawWorld, &buf, &rec );

		b3WorldId sw2 = b3CreateWorld( &wdef );
		b3World* rawWorld2 = b3GetUnlockedWorldFromId( sw2 );
		b3RecReader rdr = { 0 };
		bool ok = b3DeserializeIntoShell( buf.data, buf.size, rawWorld2, &rdr );
		free( buf.data );
		ENSURE( ok );
		uint64_t hashRestored = b3HashWorldState( rawWorld2 );
		ENSURE( hashRestored == hashBefore );
		b3World_Step( sw1, 1.0f / 60.0f, 4 );
		b3World_Step( sw2, 1.0f / 60.0f, 4 );
		ENSURE( b3HashWorldState( b3GetUnlockedWorldFromId( sw2 ) ) == b3HashWorldState( b3GetUnlockedWorldFromId( sw1 ) ) );
		b3DestroyWorld( sw2 );
		b3DestroyWorld( sw1 );
	}
	b3DestroyWorld( world );
	return 0;
}

static uint64_t RunDeterminismHash( int workers )
{
	b3WorldDef wdef = b3DefaultWorldDef();
	wdef.workerCount = workers;
	wdef.gravity = (b3Vec3){ 0.0f, -9.81f, 0.0f };
	b3WorldId world = b3CreateWorld( &wdef );

	b3VoxelDef vdef = b3DefaultVoxelDef();
	vdef.cellSize = 0.1f;
	vdef.cellCountX = 32;
	vdef.cellCountY = 16;
	vdef.cellCountZ = 32;
	b3VoxelData* data = b3CreateVoxelData( &vdef );
	b3VoxelData_FillBox( data, 0, 0, 0, 32, 6, 32, true );
	b3VoxelData_FillBox( data, 10, 6, 10, 22, 8, 22, true );

	b3BodyDef sb = b3DefaultBodyDef();
	sb.type = b3_staticBody;
	b3BodyId ground = b3CreateBody( world, &sb );
	b3ShapeDef sd = b3DefaultShapeDef();
	b3ShapeId gs = b3CreateVoxelShape( ground, &sd, data );
	b3DestroyVoxelData( data );

	b3BoxHull box = b3MakeBoxHull( 0.16f, 0.16f, 0.16f );
	b3ShapeDef bsd = b3DefaultShapeDef();
	bsd.density = 1.0f;
	uint32_t rng = 0xDEADBEEFu;
	for ( int i = 0; i < 64; ++i )
	{
		b3BodyDef db = b3DefaultBodyDef();
		db.type = b3_dynamicBody;
		db.position = (b3Pos){ 0.6 + ( i % 8 ) * 0.28, 1.2 + ( i / 16 ) * 0.45, 0.6 + ( ( i / 8 ) % 8 ) * 0.28 };
		db.rotation = b3MakeQuatFromAxisAngle( b3Normalize( (b3Vec3){ 0.3f, 0.9f, 0.2f } ), VoxelRandFloat( &rng, -1.0f, 1.0f ) );
		b3BodyId b = b3CreateBody( world, &db );
		b3CreateHullShape( b, &bsd, &box.base );
	}

	for ( int step = 0; step < 300; ++step )
	{
		if ( step == 120 )
		{
			b3VoxelEdit edits[16];
			int n = 0;
			for ( int x = 14; x < 18; ++x )
			{
				for ( int z = 14; z < 18; ++z )
				{
					edits[n++] = (b3VoxelEdit){ (int16_t)x, 7, (int16_t)z, 0, 0 };
				}
			}
			b3VoxelShape_SetCells( gs, edits, n, false );
		}
		b3World_Step( world, 1.0f / 60.0f, 4 );
	}

	uint64_t h = b3HashWorldState( b3GetUnlockedWorldFromId( world ) );
	b3DestroyWorld( world );
	return h;
}

static int TestDeterminism( void )
{
	uint64_t h1 = RunDeterminismHash( 1 );
	uint64_t h4 = RunDeterminismHash( 4 );
	uint64_t h8 = RunDeterminismHash( 8 );
	if ( h1 != h4 || h1 != h8 )
	{
		printf( "  voxel determinism mismatch: w1=0x%016llx w4=0x%016llx w8=0x%016llx\n",
				(unsigned long long)h1, (unsigned long long)h4, (unsigned long long)h8 );
		return 1;
	}
	return 0;
}

static bool TestMoverCb( b3ShapeId shapeId, const b3PlaneResult* plane, int count, void* context )
{
	B3_UNUSED( shapeId, plane );
	int* outCount = (int*)context;
	*outCount += count;
	return true;
}

static int TestAuditRegressions( void )
{
	// [BLOCKER-2] Non-multiple-of-8 5x5x5 grid with solid +X/+Y/+Z halos must report zero exposed faces on (4,4,4).
	{
		b3VoxelDef vdef = b3DefaultVoxelDef();
		vdef.cellSize = 0.1f;
		vdef.cellCountX = 5;
		vdef.cellCountY = 5;
		vdef.cellCountZ = 5;
		b3VoxelData* v = b3CreateVoxelData( &vdef );
		b3VoxelData_FillBox( v, 0, 0, 0, 5, 5, 5, true );
		b3VoxelData_FillBox( v, 5, 0, 0, 6, 5, 5, true );
		b3VoxelData_FillBox( v, 0, 5, 0, 5, 6, 5, true );
		b3VoxelData_FillBox( v, 0, 0, 5, 5, 5, 6, true );
		ENSURE( b3VoxelData_GetExposedFaces( v, 4, 4, 4 ) == 0u );
		int dIdx = b3VoxelDirIndex( v, 0, 0, 0 );
		const b3VoxelBrick* cur = v->bricks + v->directory[dIdx];
		const b3VoxelBrick* px = v->bricks + v->directory[dIdx + 1];
		const b3VoxelBrick* nx = v->bricks + v->directory[dIdx - 1];
		const b3VoxelBrick* py = v->bricks + v->directory[dIdx + v->dirStrideY];
		const b3VoxelBrick* ny = v->bricks + v->directory[dIdx - v->dirStrideY];
		const b3VoxelBrick* pz = v->bricks + v->directory[dIdx + v->dirStrideZ];
		const b3VoxelBrick* nz = v->bricks + v->directory[dIdx - v->dirStrideZ];
		uint64_t faces[6];
		b3VoxelSliceExposedMasks( cur, px, nx, py, ny, pz, nz, 4, b3VoxelInteriorSliceMask( v, 0, 0, 0, 4 ), faces );
		uint64_t bit44 = 1ULL << ( ( 4 << 3 ) | 4 );
		ENSURE( ( faces[0] & bit44 ) == 0ULL && ( faces[2] & bit44 ) == 0ULL && ( faces[4] & bit44 ) == 0ULL );

		b3Vec3 ptX = { 0.7f, 0.45f, 0.45f };
		b3Vec3 ptY = { 0.45f, 0.7f, 0.45f };
		b3ShapeCastInput scx = { { &ptX, 1, 0.05f }, { -0.4f, 0.0f, 0.0f }, 1.0f };
		b3ShapeCastInput scy = { { &ptY, 1, 0.05f }, { 0.0f, -0.4f, 0.0f }, 1.0f };
		ENSURE( !b3ShapeCastVoxel( v, &scx ).hit );
		ENSURE( !b3ShapeCastVoxel( v, &scy ).hit );
		b3DestroyVoxelData( v );
	}

	// [BLOCKER-3] Mover keeps floor plane at y == minY and emits push-out plane on deep penetration (dist == 0).
	{
		b3WorldDef wdef = b3DefaultWorldDef();
		b3WorldId w = b3CreateWorld( &wdef );
		b3VoxelDef vdef = b3DefaultVoxelDef();
		vdef.cellSize = 0.1f; vdef.cellCountX = 16; vdef.cellCountY = 16; vdef.cellCountZ = 16;
		b3VoxelData* v = b3CreateVoxelData( &vdef );
		b3VoxelData_FillBox( v, 0, 0, 0, 16, 8, 16, true );
		b3BodyDef sb = b3DefaultBodyDef();
		b3ShapeDef sd = b3DefaultShapeDef();
		b3CreateVoxelShape( b3CreateBody( w, &sb ), &sd, v );
		b3DestroyVoxelData( v );

		b3Capsule mover = { { 0.0f, 0.75f, 0.0f }, { 0.0f, 1.75f, 0.0f }, 0.3f };
		int atMinY = 0;
		b3World_CollideMoverAbove( w, (b3Pos){ 0.8, 0.0, 0.8 }, &mover, 0.80f, b3DefaultQueryFilter(), TestMoverCb, &atMinY );
		ENSURE( atMinY >= 1 );

		int embedded = 0;
		b3World_CollideMoverAbove( w, (b3Pos){ 0.8, 0.0, 0.8 }, &mover, -FLT_MAX, b3DefaultQueryFilter(), TestMoverCb, &embedded );
		ENSURE( embedded >= 1 );
		b3DestroyWorld( w );
	}

	// [WARN-1] Ray starting on upper boundary pointing outward must not falsely report t = 0 hit.
	// [WARN-2] Shape cast hitting +Y face with overlapping proxy AABB packs cardinal faceCode 2.
	{
		b3VoxelDef vdef = b3DefaultVoxelDef();
		vdef.cellSize = 0.1f; vdef.cellCountX = 8; vdef.cellCountY = 8; vdef.cellCountZ = 8;
		b3VoxelData* v = b3CreateVoxelData( &vdef );
		b3VoxelData_FillBox( v, 0, 0, 0, 8, 8, 8, true );
		b3RayCastInput edgeRay = { { 0.8f, 0.4f, 0.4f }, { 1.0f, 0.0f, 0.0f }, 1.0f };
		ENSURE( !b3RayCastVoxel( v, &edgeRay ).hit );

		b3Vec3 pts[2] = { { 0.4f, 0.9f, 0.4f }, { 0.4f, 1.1f, 0.4f } };
		b3ShapeCastInput sc = { { pts, 2, 0.05f }, { 0.0f, -0.3f, 0.0f }, 1.0f };
		b3CastOutput out = b3ShapeCastVoxel( v, &sc );
		ENSURE( out.hit );
		int hx, hy, hz, fc;
		ENSURE( b3UnpackVoxelHit( v, out.triangleIndex, &hx, &hy, &hz, &fc ) );
		ENSURE( fc == b3_voxelFacePosY );
		b3DestroyVoxelData( v );
	}

	// [WARN-3] Carving a sleeping dynamic voxel body with updateBodyMass = false still wakes it.
	{
		b3WorldDef wdef = b3DefaultWorldDef();
		wdef.gravity = (b3Vec3){ 0.0f, -9.81f, 0.0f };
		b3WorldId w = b3CreateWorld( &wdef );
		b3ShapeDef sd = b3DefaultShapeDef();
		b3VoxelDef fdef = b3DefaultVoxelDef();
		fdef.cellSize = 0.1f; fdef.cellCountX = 16; fdef.cellCountY = 8; fdef.cellCountZ = 16;
		b3VoxelData* fv = b3CreateVoxelData( &fdef );
		b3VoxelData_FillBox( fv, 0, 0, 0, 16, 4, 16, true );
		b3BodyDef sb = b3DefaultBodyDef();
		b3CreateVoxelShape( b3CreateBody( w, &sb ), &sd, fv );
		b3DestroyVoxelData( fv );

		b3VoxelDef ddef = b3DefaultVoxelDef();
		ddef.cellSize = 0.1f; ddef.cellCountX = 8; ddef.cellCountY = 8; ddef.cellCountZ = 8;
		b3VoxelData* dv = b3CreateVoxelData( &ddef );
		b3VoxelData_FillBox( dv, 0, 0, 0, 4, 8, 4, true );
		b3BodyDef db = b3DefaultBodyDef();
		db.type = b3_dynamicBody;
		db.position = (b3Pos){ 0.6, 0.4, 0.6 };
		b3ShapeDef dsd = b3DefaultShapeDef();
		dsd.density = 1.0f;
		b3BodyId b = b3CreateBody( w, &db );
		b3ShapeId ds = b3CreateVoxelShape( b, &dsd, dv );
		b3DestroyVoxelData( dv );
		for ( int s = 0; s < 300; ++s ) b3World_Step( w, 1.0f / 60.0f, 4 );
		ENSURE( !b3Body_IsAwake( b ) );

		b3VoxelEdit edits[64];
		int en = 0;
		for ( int y = 0; y < 4; ++y )
			for ( int z = 0; z < 4; ++z )
				for ( int x = 0; x < 4; ++x )
					edits[en++] = (b3VoxelEdit){ (int16_t)x, (int16_t)y, (int16_t)z, 0, 0 };
		ENSURE( b3VoxelShape_SetCells( ds, edits, en, false ) );
		ENSURE( b3Body_IsAwake( b ) );
		b3DestroyWorld( w );
	}

	// [WARN-4] Embedded dynamic voxel inside BRICK_FULL voxel emits an escape contact manifold.
	{
		b3WorldDef wdef = b3DefaultWorldDef();
		b3WorldId w = b3CreateWorld( &wdef );
		b3ShapeDef sd = b3DefaultShapeDef();
		b3VoxelDef bigDef = b3DefaultVoxelDef();
		bigDef.cellSize = 0.1f; bigDef.cellCountX = 32; bigDef.cellCountY = 32; bigDef.cellCountZ = 32;
		b3VoxelData* big = b3CreateVoxelData( &bigDef );
		b3VoxelData_FillBox( big, 0, 0, 0, 32, 32, 32, true );
		b3BodyDef sb = b3DefaultBodyDef();
		b3CreateVoxelShape( b3CreateBody( w, &sb ), &sd, big );
		b3DestroyVoxelData( big );

		b3VoxelDef smDef = b3DefaultVoxelDef();
		smDef.cellSize = 0.1f; smDef.cellCountX = 4; smDef.cellCountY = 4; smDef.cellCountZ = 4;
		b3VoxelData* sm = b3CreateVoxelData( &smDef );
		b3VoxelData_FillBox( sm, 0, 0, 0, 4, 4, 4, true );
		b3BodyDef db = b3DefaultBodyDef();
		db.type = b3_dynamicBody;
		db.position = (b3Pos){ 1.4, 1.4, 1.4 };
		b3ShapeDef dsd = b3DefaultShapeDef(); dsd.density = 1.0f;
		b3BodyId b = b3CreateBody( w, &db );
		b3CreateVoxelShape( b, &dsd, sm );
		b3DestroyVoxelData( sm );
		b3World_Step( w, 1.0f / 60.0f, 4 );
		b3ContactData cd[4];
		int cc = b3Body_GetContactData( b, cd, 4 );
		ENSURE( cc >= 1 && cd[0].manifoldCount >= 1 );
		b3DestroyWorld( w );
	}

	// [WARN-8] Sphere center embedded inside solid cell while adjacent to a wall still ejects.
	{
		b3VoxelDef vdef = b3DefaultVoxelDef();
		vdef.cellSize = 0.1f; vdef.cellCountX = 16; vdef.cellCountY = 16; vdef.cellCountZ = 16;
		b3VoxelData* v = b3CreateVoxelData( &vdef );
		b3VoxelData_FillBox( v, 0, 0, 0, 16, 8, 16, true );
		b3Shape sphShape = { 0 };
		sphShape.type = b3_sphereShape;
		sphShape.sphere = (b3Sphere){ { 0.0f, 0.0f, 0.0f }, 0.25f };
		b3Manifold m[B3_MAX_MANIFOLDS];
		b3Transform xf = { { 0.8f, 0.72f, 0.8f }, b3Quat_identity };
		int mc = b3CollideVoxelAndShape( m, B3_MAX_MANIFOLDS, v, &sphShape, xf, true );
		ENSURE( mc >= 1 );
		bool foundDeep = false;
		for ( int i = 0; i < mc; ++i )
		{
			if ( m[i].points[0].separation < -0.25f )
			{
				foundDeep = true;
			}
		}
		ENSURE( foundDeep );
		b3DestroyVoxelData( v );
	}

	// [SLAB-BACKFACE] 1-cell-thick slabs along Y/X/Z (plus rotated hull) must never emit opposing back-face pulls,
	// while deep penetration into a thick wall still resolves outward.
	{
		b3BoxHull box = b3MakeBoxHull( 0.05f, 0.05f, 0.05f );
		b3Shape boxShape = { 0 };
		boxShape.type = b3_hullShape;
		boxShape.hull = &box.base;

		// Horizontal 1-cell floor at y = 12 ([1.20, 1.30]), resting/approaching box above and rotated 45 deg.
		b3VoxelDef vdef = b3DefaultVoxelDef();
		vdef.cellSize = 0.1f; vdef.cellCountX = 16; vdef.cellCountY = 24; vdef.cellCountZ = 16;
		b3VoxelData* floorV = b3CreateVoxelData( &vdef );
		b3VoxelData_FillBox( floorV, 2, 12, 2, 14, 13, 14, true );

		b3Manifold m[B3_MAX_MANIFOLDS];
		b3Transform aboveXf = { { 0.8f, 1.355f, 0.8f }, b3Quat_identity };
		int mc = b3CollideVoxelAndShape( m, B3_MAX_MANIFOLDS, floorV, &boxShape, aboveXf, true );
		ENSURE( mc >= 1 );
		for ( int i = 0; i < mc; ++i ) ENSURE( m[i].normal.y > 0.5f );

		// Slightly penetrated from above (center = 1.29, inside the 1-cell slab closer to +Y).
		b3Transform penTopXf = { { 0.8f, 1.29f, 0.8f }, b3Quat_identity };
		mc = b3CollideVoxelAndShape( m, B3_MAX_MANIFOLDS, floorV, &boxShape, penTopXf, true );
		ENSURE( mc >= 1 );
		for ( int i = 0; i < mc; ++i ) ENSURE( m[i].normal.y > 0.5f );

		// Rotated 45 degrees resting above the 1-cell slab.
		b3Transform rotXf = { { 0.8f, 1.372f, 0.8f }, b3MakeQuatFromAxisAngle( (b3Vec3){ 0.0f, 0.0f, 1.0f }, 0.78539816f ) };
		mc = b3CollideVoxelAndShape( m, B3_MAX_MANIFOLDS, floorV, &boxShape, rotXf, true );
		ENSURE( mc >= 1 );
		for ( int i = 0; i < mc; ++i ) ENSURE( m[i].normal.y > 0.5f );

		// Dynamic drop onto 1-cell slab settles cleanly on top (y == 1.35).
		{
			b3WorldDef wdef = b3DefaultWorldDef();
			wdef.gravity = (b3Vec3){ 0.0f, -9.81f, 0.0f };
			b3WorldId w = b3CreateWorld( &wdef );
			b3BodyDef sb = b3DefaultBodyDef();
			b3ShapeDef sd = b3DefaultShapeDef();
			b3CreateVoxelShape( b3CreateBody( w, &sb ), &sd, floorV );
			b3BodyDef db = b3DefaultBodyDef();
			db.type = b3_dynamicBody;
			db.position = (b3Pos){ 0.8, 1.65, 0.8 };
			b3ShapeDef dsd = b3DefaultShapeDef(); dsd.density = 500.0f;
			b3BodyId b = b3CreateBody( w, &db );
			b3CreateHullShape( b, &dsd, &box.base );
			for ( int s = 0; s < 144; ++s ) b3World_Step( w, 1.0f / 72.0f, 4 );
			double y = b3Body_GetPosition( b ).y;
			ENSURE_SMALL( (float)( y - 1.35 ), 0.02f );
			b3DestroyWorld( w );
		}
		b3DestroyVoxelData( floorV );

		// Vertical 1-cell wall along X (x = 8) and Z (z = 8).
		b3VoxelData* wallX = b3CreateVoxelData( &vdef );
		b3VoxelData_FillBox( wallX, 8, 2, 2, 9, 14, 14, true );
		mc = b3CollideVoxelAndShape( m, B3_MAX_MANIFOLDS, wallX, &boxShape, (b3Transform){ { 0.745f, 0.8f, 0.8f }, b3Quat_identity }, true );
		ENSURE( mc >= 1 );
		for ( int i = 0; i < mc; ++i ) ENSURE( m[i].normal.x < -0.5f );
		mc = b3CollideVoxelAndShape( m, B3_MAX_MANIFOLDS, wallX, &boxShape, (b3Transform){ { 0.81f, 0.8f, 0.8f }, b3Quat_identity }, true );
		ENSURE( mc >= 1 );
		for ( int i = 0; i < mc; ++i ) ENSURE( m[i].normal.x < -0.5f );
		b3DestroyVoxelData( wallX );

		b3VoxelData* wallZ = b3CreateVoxelData( &vdef );
		b3VoxelData_FillBox( wallZ, 2, 2, 8, 14, 14, 9, true );
		mc = b3CollideVoxelAndShape( m, B3_MAX_MANIFOLDS, wallZ, &boxShape, (b3Transform){ { 0.8f, 0.8f, 0.955f }, b3Quat_identity }, true );
		ENSURE( mc >= 1 );
		for ( int i = 0; i < mc; ++i ) ENSURE( m[i].normal.z > 0.5f );
		mc = b3CollideVoxelAndShape( m, B3_MAX_MANIFOLDS, wallZ, &boxShape, (b3Transform){ { 0.8f, 0.8f, 0.89f }, b3Quat_identity }, true );
		ENSURE( mc >= 1 );
		for ( int i = 0; i < mc; ++i ) ENSURE( m[i].normal.z > 0.5f );
		b3DestroyVoxelData( wallZ );

		// Deep penetration into a thick wall still resolves outward.
		b3VoxelData* thick = b3CreateVoxelData( &vdef );
		b3VoxelData_FillBox( thick, 0, 0, 0, 16, 13, 16, true );
		mc = b3CollideVoxelAndShape( m, B3_MAX_MANIFOLDS, thick, &boxShape, (b3Transform){ { 0.8f, 1.19f, 0.8f }, b3Quat_identity }, true );
		ENSURE( mc >= 1 && m[0].normal.y > 0.5f && m[0].points[0].separation < -0.1f );
		b3DestroyVoxelData( thick );
	}

	// [SHAPECAST-SEAM] b3ShapeCastVoxel must not hit unexposed internal slab edges across a filled halo seam,
	// while still hitting real exposed faces and exposed convex edges.
	{
		b3VoxelDef vdef = b3DefaultVoxelDef();
		vdef.cellSize = 0.1f; vdef.cellCountX = 16; vdef.cellCountY = 16; vdef.cellCountZ = 16;
		b3VoxelData* v = b3CreateVoxelData( &vdef );
		// Floor slab at y = 0 ([0.0, 0.1]) spanning z = [4..16) (so z = 4 exposes NEG_Z at z = 0.4),
		// with solid -X halo at x = -1, y = 0, z = [4..16) so x = 0 seam is completely filled.
		b3VoxelData_FillBox( v, 0, 0, 4, 16, 1, 16, true );
		b3VoxelData_FillBox( v, -1, 0, 4, 0, 1, 16, true );

		// Rounded cuboid sweeping +X/+Z above y = 0.1 across x = 0.0 seam while overlapping z = [0.4..0.5] behind z = 0.4.
		b3Vec3 lo = { -0.45f, 0.102f, 0.45f };
		b3Vec3 hi = { -0.01f, 0.69f, 0.89f };
		b3Vec3 boxPts[8] = {
			{ lo.x, lo.y, lo.z }, { hi.x, lo.y, lo.z }, { lo.x, hi.y, lo.z }, { hi.x, hi.y, lo.z },
			{ lo.x, lo.y, hi.z }, { hi.x, lo.y, hi.z }, { lo.x, hi.y, hi.z }, { hi.x, hi.y, hi.z },
		};
		b3ShapeCastInput sweepSeam = { { boxPts, 8, 0.002f }, { 0.34f, 0.0f, 0.06f }, 1.0f, false };
		b3CastOutput seamOut = b3ShapeCastVoxel( v, &sweepSeam );
		ENSURE( !seamOut.hit );

		// Sweeping diagonally across the filled x = 0 seam INTO the real exposed NEG_Z face at z = 0.4 still hits cleanly.
		b3Vec3 aLo = { -0.20f, 0.01f, 0.15f };
		b3Vec3 aHi = { 0.05f, 0.09f, 0.35f };
		b3Vec3 hitPts[8] = {
			{ aLo.x, aLo.y, aLo.z }, { aHi.x, aLo.y, aLo.z }, { aLo.x, aHi.y, aLo.z }, { aHi.x, aHi.y, aLo.z },
			{ aLo.x, aLo.y, aHi.z }, { aHi.x, aLo.y, aHi.z }, { aLo.x, aHi.y, aHi.z }, { aHi.x, aHi.y, aHi.z },
		};
		b3ShapeCastInput sweepFace = { { hitPts, 8, 0.002f }, { 0.15f, 0.0f, 0.20f }, 1.0f, false };
		b3CastOutput faceOut = b3ShapeCastVoxel( v, &sweepFace );
		ENSURE( faceOut.hit && faceOut.normal.z < -0.9f );

		// Clearing the -X halo exposes the (-X, -Z) convex edge; sweeping toward it still hits.
		b3VoxelData_FillBox( v, -1, 0, 4, 0, 1, 16, false );
		b3Vec3 eLo = { -0.20f, 0.01f, 0.20f };
		b3Vec3 eHi = { -0.05f, 0.09f, 0.35f };
		b3Vec3 edgePts[8] = {
			{ eLo.x, eLo.y, eLo.z }, { eHi.x, eLo.y, eLo.z }, { eLo.x, eHi.y, eLo.z }, { eHi.x, eHi.y, eLo.z },
			{ eLo.x, eLo.y, eHi.z }, { eHi.x, eLo.y, eHi.z }, { eLo.x, eHi.y, eHi.z }, { eHi.x, eHi.y, eHi.z },
		};
		b3ShapeCastInput sweepEdge = { { edgePts, 8, 0.002f }, { 0.15f, 0.0f, 0.15f }, 1.0f, false };
		b3CastOutput edgeOut = b3ShapeCastVoxel( v, &sweepEdge );
		ENSURE( edgeOut.hit && edgeOut.normal.x < -0.1f && edgeOut.normal.z < -0.1f );

		// canEncroach = true within linear slop still reports exact contact fraction and outward normal.
		b3Vec3 cLo = { 0.50f, 0.104f, 0.60f };
		b3Vec3 cHi = { 0.70f, 0.304f, 0.80f };
		b3Vec3 encPts[8] = {
			{ cLo.x, cLo.y, cLo.z }, { cHi.x, cLo.y, cLo.z }, { cLo.x, cHi.y, cLo.z }, { cHi.x, cHi.y, cLo.z },
			{ cLo.x, cLo.y, cHi.z }, { cHi.x, cLo.y, cHi.z }, { cLo.x, cHi.y, cHi.z }, { cHi.x, cHi.y, cHi.z },
		};
		b3ShapeCastInput encCast = { { encPts, 8, 0.0f }, { 0.5f, -0.005f, 0.0f }, 1.0f, true };
		b3CastOutput encOut = b3ShapeCastVoxel( v, &encCast );
		ENSURE( encOut.hit && encOut.fraction > 0.0f && encOut.normal.y > 0.9f );

		b3DestroyVoxelData( v );
	}

	// [ELONGATED-CORNERS] Leaning planks, horizontal spear, thin-roof tool, and dynamic 8x1x1 voxel bar
	// must keep valid contact manifolds on thick/thin corners (never culled to 0).
	{
		b3VoxelDef cliffDef = b3DefaultVoxelDef();
		cliffDef.cellSize = 0.1f; cliffDef.cellCountX = 24; cliffDef.cellCountY = 24; cliffDef.cellCountZ = 24;
		b3VoxelData* cliff = b3CreateVoxelData( &cliffDef );
		b3VoxelData_FillBox( cliff, 0, 0, 0, 10, 10, 24, true );

		b3BoxHull plank = b3MakeBoxHull( 0.40f, 0.03f, 0.05f );
		b3Shape plankShape = { 0 };
		plankShape.type = b3_hullShape;
		plankShape.hull = &plank.base;
		b3Manifold m[B3_MAX_MANIFOLDS];

		for ( int deg = 30; deg <= 40; deg += 10 )
		{
			// Sloping down from the top cliff corner (1.0, 1.0), penetrating 5 mm into the corner
			// with hull center strictly below signedBack (0.90).
			float rad = -(float)deg * ( 3.14159265f / 180.0f );
			float c = cosf( rad ), s = sinf( rad );
			float along = 0.28f, perp = 0.025f;
			b3Transform xf = { { 1.0f + along * c - perp * s, 1.0f + along * s + perp * c, 1.2f },
							   b3MakeQuatFromAxisAngle( (b3Vec3){ 0.0f, 0.0f, 1.0f }, rad ) };
			ENSURE( xf.p.y < 0.90f );
			int mc = b3CollideVoxelAndShape( m, B3_MAX_MANIFOLDS, cliff, &plankShape, xf, true );
			ENSURE( mc >= 1 );
		}

		// Horizontal 80 cm spear hitting thick rock corner (+X / -Z).
		b3VoxelData* rock = b3CreateVoxelData( &cliffDef );
		b3VoxelData_FillBox( rock, 0, 0, 8, 10, 16, 24, true );
		b3BoxHull spear = b3MakeBoxHull( 0.40f, 0.02f, 0.02f );
		b3Shape spearShape = { 0 };
		spearShape.type = b3_hullShape;
		spearShape.hull = &spear.base;
		b3Transform spearXf = { { 1.37f, 0.8f, 0.785f }, b3Quat_identity };
		int smc = b3CollideVoxelAndShape( m, B3_MAX_MANIFOLDS, rock, &spearShape, spearXf, true );
		ENSURE( smc >= 1 );
		b3DestroyVoxelData( rock );

		// 40 cm tool leaning 30 deg onto a 1-cell thin roof edge (1.0, 1.1) with center at y = 1.02 (< signedMid 1.05).
		b3VoxelData* roof = b3CreateVoxelData( &cliffDef );
		b3VoxelData_FillBox( roof, 0, 10, 0, 10, 11, 24, true );
		b3BoxHull tool = b3MakeBoxHull( 0.20f, 0.02f, 0.03f );
		b3Shape toolShape = { 0 };
		toolShape.type = b3_hullShape;
		toolShape.hull = &tool.base;
		b3Transform toolXf = { { 1.15f, 1.02f, 1.2f }, b3MakeQuatFromAxisAngle( (b3Vec3){ 0.0f, 0.0f, 1.0f }, -0.52359878f ) };
		int tmc = b3CollideVoxelAndShape( m, B3_MAX_MANIFOLDS, roof, &toolShape, toolXf, true );
		ENSURE( tmc >= 1 );
		b3DestroyVoxelData( roof );

		// Dynamic 8x1x1 voxel bar leaning 30 deg onto the thick cliff corner (center below 0.90).
		{
			b3WorldDef wdef = b3DefaultWorldDef();
			b3WorldId w = b3CreateWorld( &wdef );
			b3BodyDef sb = b3DefaultBodyDef();
			b3ShapeDef sd = b3DefaultShapeDef();
			b3CreateVoxelShape( b3CreateBody( w, &sb ), &sd, cliff );

			b3VoxelDef barDef = b3DefaultVoxelDef();
			barDef.cellSize = 0.1f; barDef.cellCountX = 8; barDef.cellCountY = 1; barDef.cellCountZ = 1;
			barDef.origin = (b3Vec3){ -0.4f, -0.05f, -0.05f };
			b3VoxelData* bar = b3CreateVoxelData( &barDef );
			b3VoxelData_FillBox( bar, 0, 0, 0, 8, 1, 1, true );
			b3BodyDef db = b3DefaultBodyDef();
			db.type = b3_dynamicBody;
			db.position = (b3Pos){ 1.32, 0.85, 1.2 };
			db.rotation = b3MakeQuatFromAxisAngle( (b3Vec3){ 0.0f, 0.0f, 1.0f }, -0.52359878f );
			b3ShapeDef dsd = b3DefaultShapeDef(); dsd.density = 1.0f;
			b3BodyId bb = b3CreateBody( w, &db );
			b3CreateVoxelShape( bb, &dsd, bar );
			b3DestroyVoxelData( bar );
			b3World_Step( w, 1.0f / 72.0f, 4 );
			b3ContactData cd[8];
			int cc = b3Body_GetContactData( bb, cd, 8 );
			int totalManifolds = 0;
			for ( int i = 0; i < cc; ++i ) totalManifolds += cd[i].manifoldCount;
			ENSURE( cc >= 1 && totalManifolds >= 1 );
			b3DestroyWorld( w );
		}
		b3DestroyVoxelData( cliff );
	}

	// [FULL-HALO-BRICK] Buried 64^3 chunk with BRICK_FULL halo keeps 0 mixed bricks, 0 exposed faces,
	// and a stacked chunk penetrating 5.5 cm into y=0 pushes upward (+Y), never sucking downward.
	{
		b3VoxelDef vdef = b3DefaultVoxelDef();
		vdef.cellSize = 0.1f; vdef.cellCountX = 64; vdef.cellCountY = 64; vdef.cellCountZ = 64;
		vdef.initialBrickCapacity = 1;
		b3VoxelData* buried = b3CreateVoxelData( &vdef );
		b3VoxelData_FillBox( buried, -1, -1, -1, 65, 65, 65, true );
		ENSURE( buried->solidCellCount == 64 * 64 * 64 );
		ENSURE( buried->brickPoolCount == 2 );
		ENSURE( buried->brickPoolCapacity <= 3 );
		ENSURE( b3VoxelData_GetExposedFaces( buried, 0, 0, 0 ) == 0u );
		ENSURE( b3VoxelData_GetExposedFaces( buried, 63, 63, 63 ) == 0u );
		for ( int w = 0; w < buried->maskWordCount; ++w ) ENSURE( buried->surfaceBricks[w] == 0ULL );
		b3DestroyVoxelData( buried );

		b3VoxelData* top = b3CreateVoxelData( &vdef );
		b3VoxelData_FillBox( top, 0, 0, 0, 64, 1, 64, true );
		b3VoxelData_FillBox( top, 0, -1, 0, 64, 0, 64, true );
		ENSURE( top->brickPoolCount == 2 + 64 ); // only interior y=0 mixed bricks; y=-1 halo uses BRICK_FULL
		b3BoxHull box = b3MakeBoxHull( 0.05f, 0.05f, 0.05f );
		b3Shape boxShape = { 0 };
		boxShape.type = b3_hullShape;
		boxShape.hull = &box.base;
		b3Manifold m[B3_MAX_MANIFOLDS];
		b3Transform penXf = { { 1.0f, 0.095f, 1.0f }, b3Quat_identity }; // 5.5 cm into y=0 top (0.10)
		int mc = b3CollideVoxelAndShape( m, B3_MAX_MANIFOLDS, top, &boxShape, penXf, true );
		ENSURE( mc >= 1 );
		for ( int i = 0; i < mc; ++i ) ENSURE( m[i].normal.y > 0.5f );
		b3DestroyVoxelData( top );
	}

	return 0;
}

static int CountSurfaceBricks( const b3VoxelData* v )
{
	int count = 0;
	for ( int i = 0; i < v->maskWordCount; ++i )
	{
		count += b3PopCount64( v->surfaceBricks[i] );
	}
	return count;
}

static int TestM4Regressions( void )
{
	// 1. Pass-2 warm-start with large localCenterB offset (~3.8 m from body origin).
	{
		b3WorldDef wdef = b3DefaultWorldDef();
		b3WorldId worldId = b3CreateWorld( &wdef );
		b3World* world = b3GetUnlockedWorldFromId( worldId );

		b3VoxelDef floorDef = b3DefaultVoxelDef();
		floorDef.cellSize = 0.1f;
		floorDef.cellCountX = 64;
		floorDef.cellCountY = 4;
		floorDef.cellCountZ = 64;
		b3VoxelData* floorData = b3CreateVoxelData( &floorDef );
		b3VoxelData_FillBox( floorData, 0, 0, 0, 64, 1, 64, true );
		b3BodyDef fbd = b3DefaultBodyDef();
		b3BodyId floorBody = b3CreateBody( worldId, &fbd );
		b3ShapeDef sd = b3DefaultShapeDef();
		b3ShapeId floorShapeId = b3CreateVoxelShape( floorBody, &sd, floorData );
		b3DestroyVoxelData( floorData );

		// Off-origin dynamic voxel log: cells occupy local x=[30..38], z=[20..24] -> CoM ~ (3.4, 0.05, 2.2).
		b3VoxelDef logDef = b3DefaultVoxelDef();
		logDef.cellSize = 0.1f;
		logDef.cellCountX = 40;
		logDef.cellCountY = 2;
		logDef.cellCountZ = 28;
		b3VoxelData* logData = b3CreateVoxelData( &logDef );
		b3VoxelData_FillBox( logData, 30, 0, 20, 38, 1, 24, true );
		b3BodyDef dbd = b3DefaultBodyDef();
		dbd.type = b3_dynamicBody;
		dbd.position = (b3Pos){ 0.0, 0.10, 0.0 };
		b3BodyId logBody = b3CreateBody( worldId, &dbd );
		b3ShapeDef dsd = b3DefaultShapeDef();
		dsd.density = 1.0f;
		b3ShapeId logShapeId = b3CreateVoxelShape( logBody, &dsd, logData );
		b3DestroyVoxelData( logData );

		b3World_Step( worldId, 1.0f / 60.0f, 4 );

		// Find the live contact and force Pass 2 by scrambling featureId while keeping CoM-relative anchorB.
		b3Body* rawLog = b3Array_Get( world->bodies, logBody.index1 - 1 );
		b3Body* rawFloor = b3Array_Get( world->bodies, floorBody.index1 - 1 );
		b3Shape* shapeFloor = b3Array_Get( world->shapes, floorShapeId.index1 - 1 );
		b3Shape* shapeLog = b3Array_Get( world->shapes, logShapeId.index1 - 1 );
		ENSURE( b3Length( b3GetBodySim( world, rawLog )->localCenter ) > 3.0f );

		int ck = rawLog->headContactKey;
		b3Contact* found = NULL;
		while ( ck != B3_NULL_INDEX )
		{
			b3Contact* c = b3Array_Get( world->contacts, ck >> 1 );
			if ( c->manifoldCount > 0 && c->manifolds[0].pointCount > 0 )
			{
				found = c;
				break;
			}
			ck = c->edges[ck & 1].nextKey;
		}
		ENSURE( found != NULL );

		b3Shape* cA = b3Array_Get( world->shapes, found->shapeIdA );
		b3Shape* cB = b3Array_Get( world->shapes, found->shapeIdB );
		bool floorIsA = ( cA->id == shapeFloor->id && cB->id == shapeLog->id );
		ENSURE( floorIsA );

		for ( int i = 0; i < found->manifoldCount; ++i )
		{
			for ( int k = 0; k < found->manifolds[i].pointCount; ++k )
			{
				found->manifolds[i].points[k].featureId = 0xCAFEBABEu ^ (uint32_t)( i * 16 + k );
				found->manifolds[i].points[k].normalImpulse = 7.5f;
				found->manifolds[i].points[k].persisted = false;
			}
		}

		b3BodySim* simA = b3GetBodySim( world, rawFloor );
		b3BodySim* simB = b3GetBodySim( world, rawLog );
		b3Arena arena = b3CreateArena( 64 * 1024 );
		bool touching = b3UpdateContact( world, 0, found, shapeFloor, simA->localCenter, &simA->transform,
										 shapeLog, simB->localCenter, &simB->transform, false, &arena );
		b3DestroyArena( &arena );
		ENSURE( touching && found->manifoldCount > 0 && found->manifolds[0].pointCount > 0 );
		int persistedCount = 0;
		for ( int i = 0; i < found->manifoldCount; ++i )
		{
			for ( int k = 0; k < found->manifolds[i].pointCount; ++k )
			{
				if ( found->manifolds[i].points[k].persisted && found->manifolds[i].points[k].normalImpulse == 7.5f )
				{
					persistedCount += 1;
				}
			}
		}
		ENSURE( persistedCount == found->manifolds[0].pointCount || persistedCount > 0 );

		b3DestroyWorld( worldId );
	}

	// 2. triangleIndex owner bit (b3_meshContactTriangleB) for voxel-vs-voxel (both orientations) & compound-vs-voxel.
	{
		b3WorldDef wdef = b3DefaultWorldDef();
		b3WorldId worldId = b3CreateWorld( &wdef );
		b3World* world = b3GetUnlockedWorldFromId( worldId );

		// Small outcrop (1 surface brick).
		b3VoxelDef outDef = b3DefaultVoxelDef();
		outDef.cellSize = 0.1f;
		outDef.cellCountX = 8;
		outDef.cellCountY = 4;
		outDef.cellCountZ = 8;
		b3VoxelData* outcrop = b3CreateVoxelData( &outDef );
		b3VoxelData_FillBox( outcrop, 0, 0, 0, 8, 2, 8, true );

		// Big 28-brick dynamic tree (surfB > surfA -> swapped = true!).
		b3VoxelDef treeDef = b3DefaultVoxelDef();
		treeDef.cellSize = 0.1f;
		treeDef.cellCountX = 24;
		treeDef.cellCountY = 16;
		treeDef.cellCountZ = 16;
		b3VoxelData* tree = b3CreateVoxelData( &treeDef );
		// Checker bricks so surfaceBrickCount is large (> 1).
		for ( int bz = 0; bz < 2; ++bz )
		{
			for ( int by = 0; by < 2; ++by )
			{
				for ( int bx = 0; bx < 3; ++bx )
				{
					b3VoxelData_FillBox( tree, bx * 8, by * 8, bz * 8, bx * 8 + 6, by * 8 + 6, bz * 8 + 6, true );
				}
			}
		}
		ENSURE( tree->surfaceBrickCount > outcrop->surfaceBrickCount );
		ENSURE( tree->surfaceBrickCount == CountSurfaceBricks( tree ) );

		b3BodyDef sbd = b3DefaultBodyDef();
		b3BodyId outcropBody = b3CreateBody( worldId, &sbd );
		b3ShapeDef sd = b3DefaultShapeDef();
		b3ShapeId outcropShapeId = b3CreateVoxelShape( outcropBody, &sd, outcrop );

		b3BodyDef tbd = b3DefaultBodyDef();
		tbd.type = b3_dynamicBody;
		tbd.position = (b3Pos){ 0.0, 0.20, 0.0 };
		b3BodyId treeBody = b3CreateBody( worldId, &tbd );
		b3ShapeDef tsd = b3DefaultShapeDef();
		tsd.density = 1.0f;
		b3ShapeId treeShapeId = b3CreateVoxelShape( treeBody, &tsd, tree );

		// Test swapped = true (outcrop is shapeA, tree is shapeB -> b3_meshContactTriangleB must be set!).
		b3Shape* sOut = b3Array_Get( world->shapes, outcropShapeId.index1 - 1 );
		b3Shape* sTree = b3Array_Get( world->shapes, treeShapeId.index1 - 1 );
		b3BodySim* simOut = b3GetBodySim( world, b3Array_Get( world->bodies, outcropBody.index1 - 1 ) );
		b3BodySim* simTree = b3GetBodySim( world, b3Array_Get( world->bodies, treeBody.index1 - 1 ) );
		b3Contact cSwapped = { 0 };
		b3Arena arena = b3CreateArena( 64 * 1024 );
		bool hitSwapped = b3ComputeVoxelPairManifolds( world, &cSwapped, sOut, &simOut->transform, sTree, &simTree->transform,
													   simTree->localCenter, true, NULL, &arena );
		ENSURE( hitSwapped && cSwapped.manifoldCount > 0 );
		for ( int i = 0; i < cSwapped.manifoldCount; ++i )
		{
			for ( int k = 0; k < cSwapped.manifolds[i].pointCount; ++k )
			{
				const b3ManifoldPoint* mp = &cSwapped.manifolds[i].points[k];
				ENSURE( ( mp->meshFlags & b3_meshContactTriangleB ) != 0 );
				int gx, gy, gz, fc;
				ENSURE( b3UnpackVoxelHit( tree, mp->triangleIndex, &gx, &gy, &gz, &fc ) );
			}
		}
		b3ResizeContactManifolds( world, &cSwapped, 0 );

		// Test swapped = false (tree is shapeA, outcrop is shapeB -> b3_meshContactTriangleB must be 0!).
		b3Contact cUnswapped = { 0 };
		bool hitUnswapped = b3ComputeVoxelPairManifolds( world, &cUnswapped, sTree, &simTree->transform, sOut, &simOut->transform,
														 simOut->localCenter, true, NULL, &arena );
		ENSURE( hitUnswapped && cUnswapped.manifoldCount > 0 );
		for ( int i = 0; i < cUnswapped.manifoldCount; ++i )
		{
			for ( int k = 0; k < cUnswapped.manifolds[i].pointCount; ++k )
			{
				const b3ManifoldPoint* mp = &cUnswapped.manifolds[i].points[k];
				ENSURE( ( mp->meshFlags & b3_meshContactTriangleB ) == 0 );
				int gx, gy, gz, fc;
				ENSURE( b3UnpackVoxelHit( tree, mp->triangleIndex, &gx, &gy, &gz, &fc ) );
			}
		}
		b3ResizeContactManifolds( world, &cUnswapped, 0 );

		// Test compound-vs-voxel (flip = true -> shapeB is voxel -> b3_meshContactTriangleB must be set!).
		b3BoxHull box = b3MakeBoxHull( 0.5f, 0.1f, 0.5f );
		b3CompoundHullDef ch = {
			.hull = &box.base,
			.transform = { { 0.0f, 0.1f, 0.0f }, b3Quat_identity },
			.material = b3DefaultSurfaceMaterial(),
		};
		b3CompoundDef compDef = { .hulls = &ch, .hullCount = 1 };
		b3CompoundData* comp = b3CreateCompound( &compDef );
		b3BodyDef cbd = b3DefaultBodyDef();
		cbd.position = (b3Pos){ 10.0, 0.0, 0.0 };
		b3BodyId compBody = b3CreateBody( worldId, &cbd );
		b3ShapeDef csd = b3DefaultShapeDef();
		b3ShapeId compShapeId = b3CreateBakedCompoundShape( compBody, &csd, comp );

		b3WorldTransform compXf = { { 10.0, 0.0, 0.0 }, b3Quat_identity };
		b3WorldTransform logXf = { { 9.8, 0.10, -0.2 }, b3Quat_identity };
		b3Shape* sComp = b3Array_Get( world->shapes, compShapeId.index1 - 1 );
		sOut = b3Array_Get( world->shapes, outcropShapeId.index1 - 1 );
		b3Contact cComp = { 0 };
		cComp.childIndex = 0;
		bool hitComp = b3UpdateContact( world, 0, &cComp, sComp, b3Vec3_zero, &compXf, sOut, b3Vec3_zero, &logXf, false, &arena );
		ENSURE( hitComp && cComp.manifoldCount > 0 );
		for ( int i = 0; i < cComp.manifoldCount; ++i )
		{
			for ( int k = 0; k < cComp.manifolds[i].pointCount; ++k )
			{
				ENSURE( ( cComp.manifolds[i].points[k].meshFlags & b3_meshContactTriangleB ) != 0 );
			}
		}
		b3ResizeContactManifolds( world, &cComp, 0 );

		b3DestroyArena( &arena );
		b3DestroyVoxelData( outcrop );
		b3DestroyVoxelData( tree );
		b3DestroyWorld( worldId );
		b3DestroyCompound( comp );
	}

	// 3. Tail-brick (% 8 != 0) halo edit must not falsely collapse interior brick to EMPTY or FULL.
	{
		b3VoxelDef oddDef = b3DefaultVoxelDef();
		oddDef.cellSize = 0.02f;
		oddDef.cellCountX = 5;
		oddDef.cellCountY = 5;
		oddDef.cellCountZ = 5;
		b3VoxelData* v = b3CreateVoxelData( &oddDef );

		// Collapse-to-EMPTY hazard: two halo bits in tail brick (0,0,0), clear one -> other must survive.
		b3VoxelEdit h1[2] = { { 5, 2, 2, 1, 0 }, { 2, 5, 2, 1, 0 } };
		b3VoxelData_SetCells( v, h1, 2 );
		ENSURE( b3VoxelData_GetCell( v, 5, 2, 2 ) == true );
		ENSURE( b3VoxelData_GetCell( v, 2, 5, 2 ) == true );
		b3VoxelEdit clr = { 2, 5, 2, 0, 0 };
		b3VoxelData_SetCells( v, &clr, 1 );
		ENSURE( b3VoxelData_GetCell( v, 5, 2, 2 ) == true );
		ENSURE( v->directory[b3VoxelDirIndex( v, 0, 0, 0 )] != B3_VOXEL_BRICK_EMPTY );
		ENSURE( v->solidCellCount == 0 );
		ENSURE( v->surfaceBrickCount == 0 );

		// Collapse-to-FULL hazard: interior 5x5x5 full, halo (5,2,2)=0, set halo (2,5,2)=1 -> (5,2,2) stays 0.
		b3VoxelData_FillBox( v, 0, 0, 0, 5, 5, 5, true );
		b3VoxelEdit hClear = { 5, 2, 2, 0, 0 };
		b3VoxelData_SetCells( v, &hClear, 1 );
		ENSURE( b3VoxelData_GetCell( v, 5, 2, 2 ) == false );
		b3VoxelEdit hSet = { 2, 5, 2, 1, 0 };
		b3VoxelData_SetCells( v, &hSet, 1 );
		ENSURE( b3VoxelData_GetCell( v, 5, 2, 2 ) == false );
		ENSURE( v->directory[b3VoxelDirIndex( v, 0, 0, 0 )] != B3_VOXEL_BRICK_FULL );
		ENSURE( v->solidCellCount == 125 );
		ENSURE( v->surfaceBrickCount == CountSurfaceBricks( v ) );
		b3DestroyVoxelData( v );
	}

	// 4. Dynamic aabbMargin scales with tightLocalAABB extents instead of always B3_MAX_AABB_MARGIN.
	{
		b3WorldDef wdef = b3DefaultWorldDef();
		b3WorldId worldId = b3CreateWorld( &wdef );
		b3World* world = b3GetUnlockedWorldFromId( worldId );
		b3BodyDef dbd = b3DefaultBodyDef();
		dbd.type = b3_dynamicBody;
		b3BodyId bodyId = b3CreateBody( worldId, &dbd );
		b3ShapeDef sd = b3DefaultShapeDef();
		sd.density = 1.0f;

		b3VoxelDef emptyDef = b3DefaultVoxelDef();
		emptyDef.cellSize = 0.02f; emptyDef.cellCountX = 5; emptyDef.cellCountY = 5; emptyDef.cellCountZ = 5;
		b3VoxelData* emptyV = b3CreateVoxelData( &emptyDef );
		b3ShapeId emptyShapeId = b3CreateVoxelShape( bodyId, &sd, emptyV );
		b3Shape* emptyShape = b3Array_Get( world->shapes, emptyShapeId.index1 - 1 );
		ENSURE( emptyShape->aabbMargin == 0.0f );

		b3VoxelData* smallV = b3CreateVoxelData( &emptyDef );
		b3VoxelData_FillBox( smallV, 0, 0, 0, 5, 5, 5, true );
		b3ShapeId smallShapeId = b3CreateVoxelShape( bodyId, &sd, smallV );
		b3Shape* smallShape = b3Array_Get( world->shapes, smallShapeId.index1 - 1 );
		float expected = b3MinFloat( B3_MAX_AABB_MARGIN, B3_AABB_MARGIN_FRACTION * sqrtf( 3.0f * 0.05f * 0.05f ) );
		ENSURE( smallShape->aabbMargin < 0.5f * B3_MAX_AABB_MARGIN );
		ENSURE( fabsf( smallShape->aabbMargin - expected ) < 1.0e-5f );

		b3VoxelDef bigDef = b3DefaultVoxelDef();
		bigDef.cellSize = 0.1f; bigDef.cellCountX = 64; bigDef.cellCountY = 64; bigDef.cellCountZ = 64;
		b3VoxelData* bigV = b3CreateVoxelData( &bigDef );
		b3VoxelData_FillBox( bigV, 0, 0, 0, 64, 1, 64, true );
		b3ShapeId bigShapeId = b3CreateVoxelShape( bodyId, &sd, bigV );
		b3Shape* bigShape = b3Array_Get( world->shapes, bigShapeId.index1 - 1 );
		ENSURE( bigShape->aabbMargin == B3_MAX_AABB_MARGIN );

		b3DestroyVoxelData( emptyV );
		b3DestroyVoxelData( smallV );
		b3DestroyVoxelData( bigV );
		b3DestroyWorld( worldId );
	}

	// 5. surfaceBrickCount invariant across FillBox/SetCells/Clone and snapshot validation.
	{
		b3VoxelDef def = b3DefaultVoxelDef();
		def.cellSize = 0.1f; def.cellCountX = 24; def.cellCountY = 24; def.cellCountZ = 24;
		b3VoxelData* v = b3CreateVoxelData( &def );
		ENSURE( v->surfaceBrickCount == 0 );
		b3VoxelData_FillBox( v, 0, 0, 0, 24, 24, 24, true );
		// 3x3x3 bricks -> 26 surface bricks (center brick buried).
		ENSURE( v->surfaceBrickCount == 26 );
		ENSURE( v->surfaceBrickCount == CountSurfaceBricks( v ) );

		// Hollow out center brick (1,1,1) -> all 27 bricks become surface bricks.
		b3VoxelEdit e = { 12, 12, 12, 0, 0 };
		b3VoxelData_SetCells( v, &e, 1 );
		ENSURE( v->surfaceBrickCount == 27 );
		ENSURE( v->surfaceBrickCount == CountSurfaceBricks( v ) );

		b3VoxelData* cloned = b3CloneVoxelData( v );
		ENSURE( cloned->surfaceBrickCount == 27 );

		// Re-fill center cell -> center brick buried again (26 surface bricks).
		e.solid = 1;
		b3VoxelData_SetCells( v, &e, 1 );
		ENSURE( v->surfaceBrickCount == 26 );
		ENSURE( v->surfaceBrickCount == CountSurfaceBricks( v ) );

		// Snapshot round-trip keeps surfaceBrickCount consistent.
		b3WorldDef wdef = b3DefaultWorldDef();
		b3WorldId sw1 = b3CreateWorld( &wdef );
		b3BodyDef sbd = b3DefaultBodyDef();
		b3BodyId sb = b3CreateBody( sw1, &sbd );
		b3ShapeDef sd = b3DefaultShapeDef();
		b3CreateVoxelShape( sb, &sd, v );

		b3World* raw1 = b3GetUnlockedWorldFromId( sw1 );
		b3Recording rec = { 0 };
		b3RecBuffer buf = { 0 };
		buf.countOnly = true;
		int snapBytes = b3SerializeWorld( raw1, &buf, &rec );
		ENSURE( snapBytes > 0 );
		buf.countOnly = false;
		buf.size = 0;
		buf.capacity = snapBytes;
		buf.data = (uint8_t*)malloc( (size_t)snapBytes );
		b3SerializeWorld( raw1, &buf, &rec );

		b3WorldId sw2 = b3CreateWorld( &wdef );
		b3World* raw2 = b3GetUnlockedWorldFromId( sw2 );
		b3RecReader rdr = { 0 };
		bool ok = b3DeserializeIntoShell( buf.data, buf.size, raw2, &rdr );
		free( buf.data );
		ENSURE( ok );
		b3Shape* restoredShape = b3Array_Get( raw2->shapes, 0 );
		ENSURE( restoredShape->type == b3_voxelShape && restoredShape->voxel != NULL );
		ENSURE( restoredShape->voxel->surfaceBrickCount == 26 );
		ENSURE( restoredShape->voxel->surfaceBrickCount == CountSurfaceBricks( restoredShape->voxel ) );

		b3DestroyVoxelData( cloned );
		b3DestroyVoxelData( v );
		b3DestroyWorld( sw2 );
		b3DestroyWorld( sw1 );
	}

	return 0;
}

static int TestM4AuditFixes( void )
{
	// 1. [FIX 1] b3VoxelHasSolidInBox across 64^3 (8x8 fast path), 32^3 (single-word fast path), and general path.
	{
		// 64^3 fast path (brickCountX == 8 && brickCountY == 8)
		b3VoxelDef d64 = b3DefaultVoxelDef();
		d64.cellSize = 0.1f;
		d64.cellCountX = 64;
		d64.cellCountY = 64;
		d64.cellCountZ = 64;
		b3VoxelData* v64 = b3CreateVoxelData( &d64 );
		b3VoxelData_FillBox( v64, 0, 0, 0, 64, 2, 64, true );
		b3VoxelData_FillBox( v64, 0, 56, 0, 8, 64, 8, true );
		b3AABB air64 = { { 2.0f, 1.5f, 2.0f }, { 5.0f, 4.0f, 5.0f } };
		b3AABB floor64 = { { 2.0f, 0.15f, 2.0f }, { 2.5f, 0.5f, 2.5f } };
		b3AABB crown64 = { { 0.1f, 5.7f, 0.1f }, { 0.7f, 6.2f, 0.7f } };
		ENSURE( !b3VoxelHasSolidInBox( v64, air64 ) );
		ENSURE( b3VoxelHasSolidInBox( v64, floor64 ) );
		ENSURE( b3VoxelHasSolidInBox( v64, crown64 ) );
		b3DestroyVoxelData( v64 );

		// 32^3 fast path (maskWordCount == 1)
		b3VoxelDef d32 = b3DefaultVoxelDef();
		d32.cellSize = 0.1f;
		d32.cellCountX = 32;
		d32.cellCountY = 32;
		d32.cellCountZ = 32;
		b3VoxelData* v32 = b3CreateVoxelData( &d32 );
		b3VoxelData_FillBox( v32, 24, 24, 24, 30, 30, 30, true );
		b3AABB air32 = { { 0.0f, 0.0f, 0.0f }, { 2.3f, 2.3f, 2.3f } };
		b3AABB hit32 = { { 2.5f, 2.5f, 2.5f }, { 2.7f, 2.7f, 2.7f } };
		ENSURE( !b3VoxelHasSolidInBox( v32, air32 ) );
		ENSURE( b3VoxelHasSolidInBox( v32, hit32 ) );
		b3DestroyVoxelData( v32 );

		// 40^3 general path (5x5x5 = 125 bricks, maskWordCount == 2)
		b3VoxelDef d40 = b3DefaultVoxelDef();
		d40.cellSize = 0.1f;
		d40.cellCountX = 40;
		d40.cellCountY = 40;
		d40.cellCountZ = 40;
		b3VoxelData* v40 = b3CreateVoxelData( &d40 );
		b3VoxelData_FillBox( v40, 32, 32, 32, 36, 36, 36, true );
		b3AABB air40 = { { 0.0f, 0.0f, 0.0f }, { 3.1f, 3.1f, 3.1f } };
		b3AABB hit40 = { { 3.3f, 3.3f, 3.3f }, { 3.5f, 3.5f, 3.5f } };
		ENSURE( !b3VoxelHasSolidInBox( v40, air40 ) );
		ENSURE( b3VoxelHasSolidInBox( v40, hit40 ) );
		b3DestroyVoxelData( v40 );

		// Fast sphere moving > 2 cm/frame inside empty space of 64^3 chunk produces zero contacts,
		// and a sphere exiting solid ground cleanly drops manifolds to 0.
		b3WorldDef wdef = b3DefaultWorldDef();
		wdef.gravity = b3Vec3_zero;
		b3WorldId worldId = b3CreateWorld( &wdef );
		b3BodyDef sbd = b3DefaultBodyDef();
		b3BodyId ground = b3CreateBody( worldId, &sbd );
		b3VoxelData* chunk = b3CreateVoxelData( &d64 );
		b3VoxelData_FillBox( chunk, 0, 0, 0, 64, 1, 64, true );
		b3VoxelData_FillBox( chunk, 0, 60, 0, 8, 64, 8, true );
		b3ShapeDef sd = b3DefaultShapeDef();
		b3CreateVoxelShape( ground, &sd, chunk );
		b3DestroyVoxelData( chunk );

		b3BodyDef dbd = b3DefaultBodyDef();
		dbd.type = b3_dynamicBody;
		dbd.position = (b3Pos){ 3.2, 2.0, 3.2 };
		dbd.linearVelocity = (b3Vec3){ 2.0f, 0.0f, 0.0f };
		b3BodyId mover = b3CreateBody( worldId, &dbd );
		b3Sphere sph = { b3Vec3_zero, 0.08f };
		b3CreateSphereShape( mover, &sd, &sph );
		for ( int i = 0; i < 10; ++i )
		{
			b3World_Step( worldId, 1.0f / 60.0f, 4 );
			b3ContactData cd[4];
			ENSURE( b3Body_GetContactData( mover, cd, 4 ) == 0 );
		}

		// Start resting on floor, then lift into empty air -> contact clears cleanly.
		b3Body_SetTransform( mover, (b3Pos){ 3.2, 0.16, 3.2 }, b3Quat_identity );
		b3Body_SetLinearVelocity( mover, (b3Vec3){ 0.0f, -0.5f, 0.0f } );
		b3World_Step( worldId, 1.0f / 60.0f, 4 );
		b3ContactData cd[4];
		ENSURE( b3Body_GetContactData( mover, cd, 4 ) > 0 );
		b3Body_SetTransform( mover, (b3Pos){ 3.2, 3.0, 3.2 }, b3Quat_identity );
		b3Body_SetLinearVelocity( mover, b3Vec3_zero );
		b3World_Step( worldId, 1.0f / 60.0f, 4 );
		ENSURE( b3Body_GetContactData( mover, cd, 4 ) == 0 );

		b3DestroyWorld( worldId );
	}

	// 2. [WARN-2] Multi-material voxel-pair hit event respects b3_meshContactTriangleB.
	{
		b3WorldDef wdef = b3DefaultWorldDef();
		wdef.gravity = b3Vec3_zero;
		b3WorldId worldId = b3CreateWorld( &wdef );

		// shapeA: smaller voxel grid (1 brick), material ids {101, 202}, brick uses material 0 (101).
		b3VoxelDef defSmall = b3DefaultVoxelDef();
		defSmall.cellSize = 0.1f;
		defSmall.cellCountX = 8;
		defSmall.cellCountY = 8;
		defSmall.cellCountZ = 8;
		b3VoxelData* smallV = b3CreateVoxelData( &defSmall );
		b3VoxelEdit eSmall = { 2, 0, 2, 1, 0 };
		b3VoxelData_SetCells( smallV, &eSmall, 1 );

		// shapeB: larger voxel grid (more surface bricks -> swapped = true), material ids {303, 404}.
		b3VoxelDef defBig = b3DefaultVoxelDef();
		defBig.cellSize = 0.1f;
		defBig.cellCountX = 24;
		defBig.cellCountY = 16;
		defBig.cellCountZ = 24;
		b3VoxelData* bigV = b3CreateVoxelData( &defBig );
		b3VoxelData_FillBox( bigV, 0, 0, 0, 24, 4, 24, true );
		// Tag brick (1,0,1) with material index 1 (404).
		for ( int z = 8; z < 16; ++z )
		{
			for ( int x = 8; x < 16; ++x )
			{
				b3VoxelEdit eb = { x, 3, z, 1, 1 };
				b3VoxelData_SetCells( bigV, &eb, 1 );
			}
		}

		b3SurfaceMaterial matsA[2] = { b3DefaultSurfaceMaterial(), b3DefaultSurfaceMaterial() };
		matsA[0].userMaterialId = 101ULL;
		matsA[1].userMaterialId = 202ULL;
		b3SurfaceMaterial matsB[2] = { b3DefaultSurfaceMaterial(), b3DefaultSurfaceMaterial() };
		matsB[0].userMaterialId = 303ULL;
		matsB[1].userMaterialId = 404ULL;

		// Place smallV (shapeA) dropping onto bigV (shapeB) brick (1,0,1) (x,z in [0.8, 1.6], top y=0.4).
		b3BodyDef bdA = b3DefaultBodyDef();
		bdA.type = b3_dynamicBody;
		bdA.position = (b3Pos){ 1.0, 0.48, 1.0 };
		bdA.linearVelocity = (b3Vec3){ 0.0f, -5.0f, 0.0f };
		b3BodyId bodyA = b3CreateBody( worldId, &bdA );
		b3ShapeDef sdA = b3DefaultShapeDef();
		sdA.enableHitEvents = true;
		sdA.density = 1.0f;
		sdA.materials = matsA;
		sdA.materialCount = 2;
		b3ShapeId smallShapeId = b3CreateVoxelShape( bodyA, &sdA, smallV );

		b3BodyDef bdB = b3DefaultBodyDef();
		bdB.type = b3_staticBody;
		bdB.position = (b3Pos){ 0.0, 0.0, 0.0 };
		b3BodyId bodyB = b3CreateBody( worldId, &bdB );
		b3ShapeDef sdB = b3DefaultShapeDef();
		sdB.enableHitEvents = true;
		sdB.materials = matsB;
		sdB.materialCount = 2;
		b3CreateVoxelShape( bodyB, &sdB, bigV );

		bool sawHit = false;
		for ( int i = 0; i < 20; ++i )
		{
			b3World_Step( worldId, 1.0f / 60.0f, 4 );
			b3ContactEvents ev = b3World_GetContactEvents( worldId );
			if ( ev.hitCount > 0 )
			{
				b3ContactHitEvent h = ev.hitEvents[0];
				bool smallIsA = ( h.shapeIdA.index1 == smallShapeId.index1 );
				uint64_t idSmall = smallIsA ? h.userMaterialIdA : h.userMaterialIdB;
				uint64_t idBig = smallIsA ? h.userMaterialIdB : h.userMaterialIdA;
				ENSURE( idSmall == 101ULL );
				ENSURE( idBig == 404ULL );
				sawHit = true;
				break;
			}
		}
		ENSURE( sawHit );

		b3DestroyVoxelData( smallV );
		b3DestroyVoxelData( bigV );
		b3DestroyWorld( worldId );
	}

	// 3. [WARN-3] Diagonal + halo on % 8 != 0 tail brick (brick (0, -1, 0), cell (5, -1, 0)).
	{
		b3VoxelDef oddDef = b3DefaultVoxelDef();
		oddDef.cellSize = 0.02f;
		oddDef.cellCountX = 5;
		oddDef.cellCountY = 5;
		oddDef.cellCountZ = 5;
		b3VoxelData* v = b3CreateVoxelData( &oddDef );

		// Collapse-to-EMPTY check: (5, -1, 0) and (2, -1, 0) both live in halo brick (0, -1, 0).
		b3VoxelEdit hSet[2] = { { 5, -1, 0, 1, 0 }, { 2, -1, 0, 1, 0 } };
		b3VoxelData_SetCells( v, hSet, 2 );
		ENSURE( b3VoxelData_GetCell( v, 5, -1, 0 ) == true );
		b3VoxelEdit hClr = { 2, -1, 0, 0, 0 };
		b3VoxelData_SetCells( v, &hClr, 1 );
		ENSURE( b3VoxelData_GetCell( v, 5, -1, 0 ) == true );

		// Collapse-to-FULL check: fill all valid diagonal halo cells in brick (0, -1, 0) except (5, -1, 0).
		b3VoxelData_FillBox( v, -1, -1, -1, 6, 0, 6, true );
		b3VoxelEdit hHole = { 5, -1, 0, 0, 0 };
		b3VoxelData_SetCells( v, &hHole, 1 );
		ENSURE( b3VoxelData_GetCell( v, 5, -1, 0 ) == false );
		b3VoxelEdit hFill = { 2, -1, 0, 1, 0 };
		b3VoxelData_SetCells( v, &hFill, 1 );
		ENSURE( b3VoxelData_GetCell( v, 5, -1, 0 ) == false );
		b3DestroyVoxelData( v );
	}

	// 4. [WARN-1] 25 m/s dynamic b3_voxelShape drop onto a 10 cm static b3_voxelShape floor.
	// Moving b3_voxelShape CCD is intentionally off (solver.c:538; no voxel-vs-voxel TOI);
	// verify no assert/crash and record whether the fast 10 cm block passes through.
	{
		b3WorldDef wdef = b3DefaultWorldDef();
		b3WorldId worldId = b3CreateWorld( &wdef );
		b3BodyDef sbd = b3DefaultBodyDef();
		b3BodyId ground = b3CreateBody( worldId, &sbd );
		b3VoxelDef floorDef = b3DefaultVoxelDef();
		floorDef.cellSize = 0.1f;
		floorDef.cellCountX = 32;
		floorDef.cellCountY = 4;
		floorDef.cellCountZ = 32;
		b3VoxelData* floorV = b3CreateVoxelData( &floorDef );
		b3VoxelData_FillBox( floorV, 0, 0, 0, 32, 1, 32, true );
		b3ShapeDef sd = b3DefaultShapeDef();
		b3CreateVoxelShape( ground, &sd, floorV );
		b3DestroyVoxelData( floorV );

		b3BodyDef dbd = b3DefaultBodyDef();
		dbd.type = b3_dynamicBody;
		dbd.position = (b3Pos){ 1.5, 0.25, 1.5 };
		dbd.linearVelocity = (b3Vec3){ 0.0f, -25.0f, 0.0f };
		b3BodyId drop = b3CreateBody( worldId, &dbd );
		b3VoxelDef cubeDef = b3DefaultVoxelDef();
		cubeDef.cellSize = 0.02f;
		cubeDef.cellCountX = 5;
		cubeDef.cellCountY = 5;
		cubeDef.cellCountZ = 5;
		b3VoxelData* cubeV = b3CreateVoxelData( &cubeDef );
		b3VoxelData_FillBox( cubeV, 0, 0, 0, 5, 5, 5, true );
		sd.density = 1.0f;
		b3CreateVoxelShape( drop, &sd, cubeV );
		b3DestroyVoxelData( cubeV );

		for ( int i = 0; i < 10; ++i )
		{
			b3World_Step( worldId, 1.0f / 72.0f, 4 );
		}
		b3Pos endPos = b3Body_GetPosition( drop );
		printf( "  [WARN-1] 25 m/s voxel drop onto 10 cm floor ended at y=%.3f (%s)\n", (double)endPos.y,
				endPos.y < 0.0 ? "tunneled" : "stopped" );
		b3DestroyWorld( worldId );
	}

	return 0;
}

static int TestSurfaceTightAabbAndCrossSlabSeam( void )
{
	// 1. Verify 32x16x32 slab metadata (maskWordCount == 1, 288-byte halo directory)
	//    and in-place tightLocalAABB shrinking to exposed surfaceBricks only.
	{
		b3VoxelDef def = b3DefaultVoxelDef();
		def.cellSize = 0.1f;
		def.cellCountX = 32;
		def.cellCountY = 16;
		def.cellCountZ = 32;
		b3VoxelData* v = b3CreateVoxelData( &def );
		ENSURE( v != NULL );
		ENSURE( v->brickCountX == 4 && v->brickCountY == 2 && v->brickCountZ == 4 );
		ENSURE( v->maskWordCount == 1 );
		int dirCount = v->dirStrideZ * ( v->brickCountZ + 2 );
		ENSURE( dirCount == 144 );
		ENSURE( (size_t)dirCount * sizeof( uint16_t ) == 288u );

		// Fully buried slab with solid 1-cell halos on all 6 faces -> surfaceBrickCount == 0,
		// tightLocalAABB falls back to solidBricks [0..3.2, 0..1.6, 0..3.2].
		b3VoxelData_FillBox( v, -1, -1, -1, 33, 17, 33, true );
		ENSURE( v->solidCellCount == 32 * 16 * 32 );
		ENSURE( v->surfaceBrickCount == 0 );
		ENSURE( v->tightLocalAABB.lowerBound.y < 1.0e-5f );
		ENSURE( fabsf( v->tightLocalAABB.upperBound.y - 1.6f ) < 1.0e-5f );

		// Expose only the top plane y=15 by clearing halo y=16 -> tightLocalAABB shrinks to 0.10m thick.
		b3VoxelData_FillBox( v, 0, 16, 0, 32, 17, 32, false );
		ENSURE( v->surfaceBrickCount == 16 );
		ENSURE( fabsf( v->tightLocalAABB.lowerBound.x - 0.0f ) < 1.0e-5f );
		ENSURE( fabsf( v->tightLocalAABB.upperBound.x - 3.2f ) < 1.0e-5f );
		ENSURE( fabsf( v->tightLocalAABB.lowerBound.y - 1.5f ) < 1.0e-5f );
		ENSURE( fabsf( v->tightLocalAABB.upperBound.y - 1.6f ) < 1.0e-5f );
		ENSURE( fabsf( v->tightLocalAABB.lowerBound.z - 0.0f ) < 1.0e-5f );
		ENSURE( fabsf( v->tightLocalAABB.upperBound.z - 3.2f ) < 1.0e-5f );

		// Re-covering the halo via SetCells shrinks surfaceBrickCount back to 0 and falls back to solidBricks.
		b3VoxelData_FillBox( v, 0, 16, 0, 32, 17, 32, true );
		ENSURE( v->surfaceBrickCount == 0 );
		ENSURE( v->tightLocalAABB.lowerBound.y < 1.0e-5f );

		// Carve one interior cell (16, 15, 16) via SetCells -> exposes only its 5 interior neighbors.
		// (16, 15, 16) is adjacent to (15,15,16), (17,15,16), (16,14,16), (16,15,15), (16,15,17).
		b3VoxelEdit carve = { 16, 15, 16, 0, 0 };
		b3VoxelData_SetCells( v, &carve, 1 );
		ENSURE( v->surfaceBrickCount > 0 );
		ENSURE( fabsf( v->tightLocalAABB.lowerBound.x - 1.5f ) < 1.0e-4f );
		ENSURE( fabsf( v->tightLocalAABB.upperBound.x - 1.8f ) < 1.0e-4f );
		ENSURE( fabsf( v->tightLocalAABB.lowerBound.y - 1.4f ) < 1.0e-4f );
		ENSURE( fabsf( v->tightLocalAABB.upperBound.y - 1.6f ) < 1.0e-4f );
		ENSURE( fabsf( v->tightLocalAABB.lowerBound.z - 1.5f ) < 1.0e-4f );
		ENSURE( fabsf( v->tightLocalAABB.upperBound.z - 1.8f ) < 1.0e-4f );

		// Clear halo y=16 via single-cell SetCells on (16, 16, 16) -> exposes (16, 15, 16) if filled,
		// so test SetCells filling (16, 15, 16) back -> surfaceBrickCount returns to 0.
		b3VoxelEdit refill = { 16, 15, 16, 1, 0 };
		b3VoxelData_SetCells( v, &refill, 1 );
		ENSURE( v->surfaceBrickCount == 0 );

		// Clearing all interior cells collapses tightLocalAABB to origin..origin.
		b3VoxelData_FillBox( v, 0, 0, 0, 32, 16, 32, false );
		ENSURE( v->solidCellCount == 0 );
		ENSURE( v->surfaceBrickCount == 0 );
		ENSURE( v->tightLocalAABB.lowerBound.x == v->origin.x &&
				v->tightLocalAABB.upperBound.x == v->origin.x );
		b3DestroyVoxelData( v );
	}

	// 2. Single-voxel crater carving inside a solid surface slab updates broadphase proxy cleanly
	//    and keeps cross-slab seams (X=3.2, Y=1.6, Z=3.2) completely smooth.
	{
		b3WorldDef wdef = b3DefaultWorldDef();
		wdef.gravity = (b3Vec3){ 0.0f, -9.81f, 0.0f };
		b3WorldId worldId = b3CreateWorld( &wdef );
		b3BodyDef sbd = b3DefaultBodyDef();
		b3BodyId ground = b3CreateBody( worldId, &sbd );
		b3ShapeDef sd = b3DefaultShapeDef();
		sd.baseMaterial.friction = 0.0f;
		sd.baseMaterial.restitution = 0.0f;

		// Build 2x2 horizontal slabs at sy=0 (y=0..1.6, top plane y=1.6) with full halos across seams.
		for ( int sz = 0; sz < 2; ++sz )
		{
			for ( int sx = 0; sx < 2; ++sx )
			{
				b3VoxelDef def = b3DefaultVoxelDef();
				def.cellSize = 0.1f;
				def.origin = (b3Vec3){ (float)sx * 3.2f, 0.0f, (float)sz * 3.2f };
				def.cellCountX = 32;
				def.cellCountY = 16;
				def.cellCountZ = 32;
				b3VoxelData* slab = b3CreateVoxelData( &def );
				b3VoxelData_FillBox( slab, 0, 0, 0, 32, 16, 32, true );
				// Populate internal XZ neighbor halos across X=32 and Z=32 seams.
				if ( sx == 0 ) b3VoxelData_FillBox( slab, 32, 0, 0, 33, 16, 32, true );
				if ( sx == 1 ) b3VoxelData_FillBox( slab, -1, 0, 0, 0, 16, 32, true );
				if ( sz == 0 ) b3VoxelData_FillBox( slab, 0, 0, 32, 32, 16, 33, true );
				if ( sz == 1 ) b3VoxelData_FillBox( slab, 0, 0, -1, 32, 16, 0, true );
				// Cover outer slab sides and bottom so only top y=15 plane is exposed (0.10m AABB height!).
				if ( sx == 0 ) b3VoxelData_FillBox( slab, -1, 0, -1, 0, 16, 33, true );
				if ( sx == 1 ) b3VoxelData_FillBox( slab, 32, 0, -1, 33, 16, 33, true );
				if ( sz == 0 ) b3VoxelData_FillBox( slab, -1, 0, -1, 33, 16, 0, true );
				if ( sz == 1 ) b3VoxelData_FillBox( slab, -1, 0, 32, 33, 16, 33, true );
				b3VoxelData_FillBox( slab, -1, -1, -1, 33, 0, 33, true );
				ENSURE( fabsf( slab->tightLocalAABB.lowerBound.y - 1.5f ) < 1.0e-5f );
				ENSURE( fabsf( slab->tightLocalAABB.upperBound.y - 1.6f ) < 1.0e-5f );
				b3CreateVoxelShape( ground, &sd, slab );
				b3DestroyVoxelData( slab );
			}
		}

		// Slide box, sphere, and capsule diagonally across the (3.2, 3.2) 4-slab corner at 2, 8, 20 m/s.
		const float speeds[3] = { 2.0f, 8.0f, 20.0f };
		for ( int sk = 0; sk < 3; ++sk )
		{
			for ( int si = 0; si < 3; ++si )
			{
				b3BodyDef dbd = b3DefaultBodyDef();
				dbd.type = b3_dynamicBody;
				dbd.fixedRotation = true;
				dbd.position = (b3Pos){ 1.2, 1.85, 1.2 };
				b3BodyId b = b3CreateBody( worldId, &dbd );
				if ( sk == 0 )
				{
					b3BoxHull bx = b3MakeBoxHull( 0.25f, 0.25f, 0.25f );
					b3CreateHullShape( b, &sd, &bx.base );
				}
				else if ( sk == 1 )
				{
					b3Sphere sp = { b3Vec3_zero, 0.25f };
					b3CreateSphereShape( b, &sd, &sp );
				}
				else
				{
					b3Capsule cp = { { -0.2f, 0.0f, 0.0f }, { 0.2f, 0.0f, 0.0f }, 0.25f };
					b3CreateCapsuleShape( b, &sd, &cp );
				}
				for ( int i = 0; i < 10; ++i )
				{
					b3World_Step( worldId, 1.0f / 60.0f, 4 );
				}
				float d = speeds[si] * 0.70710678f;
				b3Body_SetLinearVelocity( b, (b3Vec3){ d, 0.0f, d } );
				float maxVy = 0.0f;
				for ( int i = 0; i < 120; ++i )
				{
					b3World_Step( worldId, 1.0f / 60.0f, 4 );
					float vy = fabsf( b3Body_GetLinearVelocity( b ).y );
					if ( vy > maxVy ) maxVy = vy;
					b3Pos p = b3Body_GetPosition( b );
					if ( p.x > 5.0 || p.z > 5.0 ) break;
				}
				ENSURE( maxVy < 1.0e-4f );
				b3DestroyBody( b );
			}
		}

		// Vertical Y=1.6 seam across two stacked 32x16x32 slabs on the same static body.
		b3World_SetGravity( worldId, (b3Vec3){ -9.81f, 0.0f, 0.0f } );
		b3BodyId wall = b3CreateBody( worldId, &sbd );
		for ( int sy = 0; sy < 2; ++sy )
		{
			b3VoxelDef def = b3DefaultVoxelDef();
			def.cellSize = 0.1f;
			def.origin = (b3Vec3){ 20.0f, (float)sy * 1.6f, 0.0f };
			def.cellCountX = 32;
			def.cellCountY = 16;
			def.cellCountZ = 32;
			b3VoxelData* slab = b3CreateVoxelData( &def );
			b3VoxelData_FillBox( slab, 0, 0, 0, 8, 16, 32, true );
			if ( sy == 0 ) b3VoxelData_FillBox( slab, 0, 16, 0, 8, 17, 32, true );
			if ( sy == 1 ) b3VoxelData_FillBox( slab, 0, -1, 0, 8, 0, 32, true );
			b3CreateVoxelShape( wall, &sd, slab );
			b3DestroyVoxelData( slab );
		}
		b3BodyDef wdbd = b3DefaultBodyDef();
		wdbd.type = b3_dynamicBody;
		wdbd.fixedRotation = true;
		wdbd.position = (b3Pos){ 21.05, 0.8, 1.6 };
		b3BodyId slider = b3CreateBody( worldId, &wdbd );
		b3BoxHull bx = b3MakeBoxHull( 0.25f, 0.25f, 0.25f );
		b3CreateHullShape( slider, &sd, &bx.base );
		for ( int i = 0; i < 10; ++i ) b3World_Step( worldId, 1.0f / 60.0f, 4 );
		b3Body_SetLinearVelocity( slider, (b3Vec3){ 0.0f, 8.0f, 0.0f } );
		float maxVx = 0.0f;
		for ( int i = 0; i < 40; ++i )
		{
			b3World_Step( worldId, 1.0f / 60.0f, 4 );
			float vx = fabsf( b3Body_GetLinearVelocity( slider ).x );
			if ( vx > maxVx ) maxVx = vx;
			if ( b3Body_GetPosition( slider ).y > 2.7 ) break;
		}
		ENSURE( maxVx < 1.0e-4f );
		b3DestroyWorld( worldId );
	}

	// 3. Embedded convex shape inside a solid L-corner overlapping tightLocalAABB still escapes.
	{
		b3WorldDef wdef = b3DefaultWorldDef();
		wdef.gravity = b3Vec3_zero;
		b3WorldId worldId = b3CreateWorld( &wdef );
		b3BodyDef sbd = b3DefaultBodyDef();
		b3BodyId ground = b3CreateBody( worldId, &sbd );
		b3VoxelDef def = b3DefaultVoxelDef();
		def.cellSize = 0.1f;
		def.cellCountX = 32;
		def.cellCountY = 16;
		def.cellCountZ = 32;
		b3VoxelData* slab = b3CreateVoxelData( &def );
		b3VoxelData_FillBox( slab, 0, 0, 0, 32, 16, 32, true );
		b3ShapeDef sd = b3DefaultShapeDef();
		b3CreateVoxelShape( ground, &sd, slab );
		b3DestroyVoxelData( slab );

		b3BodyDef dbd = b3DefaultBodyDef();
		dbd.type = b3_dynamicBody;
		dbd.position = (b3Pos){ 1.6, 0.8, 1.6 };
		b3BodyId emb = b3CreateBody( worldId, &dbd );
		b3Sphere sp = { b3Vec3_zero, 0.08f };
		b3CreateSphereShape( emb, &sd, &sp );
		b3World_Step( worldId, 1.0f / 60.0f, 4 );
		b3ContactData cd[4];
		ENSURE( b3Body_GetContactData( emb, cd, 4 ) > 0 );
		b3DestroyWorld( worldId );
	}

	return 0;
}

static int TestFillBoxesSetCellsSkipAndBuriedQuery( void )
{
	// 1. b3VoxelData_FillBoxes batch parity vs per-box b3VoxelData_FillBox (including NULL/0, halos).
	{
		b3VoxelData_FillBoxes( NULL, NULL, 0 );
		b3VoxelDef def = b3DefaultVoxelDef();
		def.cellSize = 0.1f;
		def.cellCountX = 32;
		def.cellCountY = 16;
		def.cellCountZ = 32;
		b3VoxelData* batch = b3CreateVoxelData( &def );
		b3VoxelData* single = b3CreateVoxelData( &def );
		b3VoxelData_FillBoxes( batch, NULL, 0 );

		const b3VoxelBox boxes[] = {
			{ 0, 0, 0, 32, 4, 32, 1, 0 },
			{ 8, 4, 8, 16, 12, 16, 1, 0 },
			{ -1, 0, -1, 33, 4, 0, 1, 0 },
			{ 32, 0, 0, 33, 4, 32, 1, 0 },
			{ 10, 4, 10, 14, 10, 14, 0, 0 },
			{ 0, 0, 0, 0, 0, 0, 1, 0 },
		};
		const int n = (int)( sizeof( boxes ) / sizeof( boxes[0] ) );
		b3VoxelData_FillBoxes( batch, boxes, n );
		for ( int i = 0; i < n; ++i )
		{
			b3VoxelData_FillBox( single, boxes[i].x0, boxes[i].y0, boxes[i].z0,
								 boxes[i].x1, boxes[i].y1, boxes[i].z1, boxes[i].solid != 0 );
		}
		ENSURE( batch->solidCellCount == single->solidCellCount );
		ENSURE( batch->surfaceBrickCount == single->surfaceBrickCount );
		ENSURE( batch->solidBricks[0] == single->solidBricks[0] );
		ENSURE( batch->surfaceBricks[0] == single->surfaceBricks[0] );
		ENSURE( fabsf( batch->tightLocalAABB.lowerBound.x - single->tightLocalAABB.lowerBound.x ) < 1.0e-6f );
		ENSURE( fabsf( batch->tightLocalAABB.lowerBound.y - single->tightLocalAABB.lowerBound.y ) < 1.0e-6f );
		ENSURE( fabsf( batch->tightLocalAABB.lowerBound.z - single->tightLocalAABB.lowerBound.z ) < 1.0e-6f );
		ENSURE( fabsf( batch->tightLocalAABB.upperBound.x - single->tightLocalAABB.upperBound.x ) < 1.0e-6f );
		ENSURE( fabsf( batch->tightLocalAABB.upperBound.y - single->tightLocalAABB.upperBound.y ) < 1.0e-6f );
		ENSURE( fabsf( batch->tightLocalAABB.upperBound.z - single->tightLocalAABB.upperBound.z ) < 1.0e-6f );
		b3DestroyVoxelData( batch );
		b3DestroyVoxelData( single );
	}

	// 2. Strict-interior SetCells skip vs boundary-adjacent carve exposing inner neighbor.
	{
		b3VoxelDef def = b3DefaultVoxelDef();
		def.cellSize = 0.1f;
		def.cellCountX = 32;
		def.cellCountY = 16;
		def.cellCountZ = 32;
		b3VoxelData* v = b3CreateVoxelData( &def );
		const b3VoxelBox init[] = {
			{ -1, -1, -1, 33, 17, 33, 1, 0 },
			{ 0, 16, 0, 32, 17, 32, 0, 0 },
		};
		b3VoxelData_FillBoxes( v, init, 2 );
		// Only y=15 plane is exposed: tightLocalAABB.y = [1.5, 1.6].
		ENSURE( fabsf( v->tightLocalAABB.lowerBound.y - 1.5f ) < 1.0e-5f );

		// Carving strictly buried cell (16, 4, 16) exposes neighbors at y=3..5, expanding minY down to 0.3.
		b3VoxelEdit deep = { 16, 4, 16, 0, 0 };
		b3VoxelData_SetCells( v, &deep, 1 );
		ENSURE( fabsf( v->tightLocalAABB.lowerBound.y - 0.3f ) < 1.0e-5f );

		// Carving (16, 10, 16) lies strictly inside [0..3.2, 0.3..1.6, 0..3.2] (edit-1 >= 0.9 > 0.3).
		b3VoxelEdit strictIn = { 16, 10, 16, 0, 0 };
		b3VoxelData_SetCells( v, &strictIn, 1 );
		ENSURE( fabsf( v->tightLocalAABB.lowerBound.y - 0.3f ) < 1.0e-5f );
		ENSURE( fabsf( v->tightLocalAABB.upperBound.y - 1.6f ) < 1.0e-5f );

		// Carving (16, 3, 16) is adjacent to y=3 and exposes (16, 2, 16), so lowerBound.y MUST drop to 0.2!
		b3VoxelEdit edgeAdj = { 16, 3, 16, 0, 0 };
		b3VoxelData_SetCells( v, &edgeAdj, 1 );
		ENSURE( fabsf( v->tightLocalAABB.lowerBound.y - 0.2f ) < 1.0e-5f );

		// Re-covering the top halo drops surfaceBrickCount to 0 only after filling carved cells back.
		b3VoxelEdit restore[] = {
			{ 16, 4, 16, 1, 0 },
			{ 16, 10, 16, 1, 0 },
			{ 16, 3, 16, 1, 0 },
		};
		b3VoxelData_SetCells( v, restore, 3 );
		ENSURE( fabsf( v->tightLocalAABB.lowerBound.y - 1.5f ) < 1.0e-5f );
		b3VoxelData_FillBox( v, 0, 16, 0, 32, 17, 32, true );
		ENSURE( v->surfaceBrickCount == 0 );
		ENSURE( v->tightLocalAABB.lowerBound.y < 1.0e-5f );
		b3DestroyVoxelData( v );
	}

	// 3. b3OverlapVoxel and b3ShapeCastVoxel (t=0) detect solid rock beneath a slab's exposed tightLocalAABB.
	{
		b3VoxelDef def = b3DefaultVoxelDef();
		def.cellSize = 0.1f;
		def.cellCountX = 32;
		def.cellCountY = 16;
		def.cellCountZ = 32;
		b3VoxelData* slab = b3CreateVoxelData( &def );
		const b3VoxelBox boxes[] = {
			{ -1, -1, -1, 33, 17, 33, 1, 0 },
			{ 0, 16, 0, 32, 17, 32, 0, 0 },
		};
		b3VoxelData_FillBoxes( slab, boxes, 2 );
		// Surface tightLocalAABB only covers y = [1.5, 1.6].
		ENSURE( fabsf( slab->tightLocalAABB.lowerBound.y - 1.5f ) < 1.0e-5f );
		ENSURE( fabsf( slab->tightLocalAABB.upperBound.y - 1.6f ) < 1.0e-5f );

		b3Vec3 pt = { 1.6f, 0.4f, 1.6f };
		b3ShapeProxy buriedProxy = { &pt, 1, 0.05f };
		b3Transform idXf = { b3Vec3_zero, b3Quat_identity };
		ENSURE( b3OverlapVoxel( slab, idXf, &buriedProxy ) );

		b3ShapeCastInput sc = { { &pt, 1, 0.05f }, { 0.0f, 0.2f, 0.0f }, 1.0f, false };
		b3CastOutput out = b3ShapeCastVoxel( slab, &sc );
		ENSURE( out.hit && out.fraction == 0.0f );

		// Air pocket carved strictly underneath tightLocalAABB reports no overlap and no t=0 hit
		// (sweeping +0.2 m hits the pocket ceiling at y=0.6 with fraction > 0).
		b3VoxelData_FillBox( slab, 14, 2, 14, 18, 6, 18, false );
		ENSURE( !b3OverlapVoxel( slab, idXf, &buriedProxy ) );
		b3CastOutput pocketOut = b3ShapeCastVoxel( slab, &sc );
		ENSURE( pocketOut.hit && pocketOut.fraction > 0.0f && pocketOut.normal.y < -0.9f );
		b3DestroyVoxelData( slab );
	}

	return 0;
}

static int TestBoxVsVoxelMatchesGeneralHull( void )
{
	// 1. SWAR byte-nonzero extraction matches scalar byte scan across sparse & full patterns.
	{
		uint64_t patterns[] = {
			0ULL,
			1ULL,
			0x80ULL,
			0x0100000000000000ULL,
			0x8000000000000000ULL,
			0x00FF018000024001ULL,
			0xFFFFFFFFFFFFFFFFULL,
		};
		for ( size_t p = 0; p < sizeof( patterns ) / sizeof( patterns[0] ); ++p )
		{
			uint64_t v = patterns[p];
			uint32_t expected = 0u;
			for ( int b = 0; b < 8; ++b )
			{
				if ( ( v & ( 0xFFULL << ( b * 8 ) ) ) != 0ULL )
				{
					expected |= 1u << b;
				}
			}
			ENSURE( b3VoxelByteNonZeroMask( v ) == expected );
		}
	}

	// 2. Non-box 8-vertex frustum/prism MUST NOT misclassify as an orthogonal box.
	{
		b3Vec3 frustumPts[8] = {
			{ -0.3f, -0.2f, -0.3f }, { 0.3f, -0.2f, -0.3f }, { 0.3f, -0.2f, 0.3f }, { -0.3f, -0.2f, 0.3f },
			{ -0.2f, 0.2f, -0.2f },	 { 0.2f, 0.2f, -0.2f },	 { 0.2f, 0.2f, 0.2f },	{ -0.2f, 0.2f, 0.2f },
		};
		b3HullData* frustum = b3CreateHull( frustumPts, 8, 8 );
		ENSURE( frustum != NULL );
		b3Vec3 c, h;
		b3Matrix3 r;
		ENSURE( !b3IsOrthogonalBoxHull( frustum, &c, &h, &r ) );
		b3DestroyHull( frustum );
	}

	// 3. Exact candidate parity (normal, point, separation, feature pair, triangleIndex) between
	// b3GatherVoxelBoxCandidates and b3GatherVoxelHullCandidatesGeneral across faces, edges, corners, seams.
	b3VoxelDef def = b3DefaultVoxelDef();
	def.cellSize = 0.1f;
	def.cellCountX = 24;
	def.cellCountY = 16;
	def.cellCountZ = 24;
	b3VoxelData* terrain = b3CreateVoxelData( &def );
	b3VoxelBox terrainBoxes[] = {
		{ 0, 0, 0, 24, 4, 24, 1, 0 },
		{ 10, 4, 8, 16, 7, 16, 1, 0 },
		{ 12, 4, 10, 14, 6, 12, 0, 0 },
		{ 4, 4, 10, 7, 6, 13, 1, 0 },
	};
	b3VoxelData_FillBoxes( terrain, terrainBoxes, 4 );

	b3Arena arena = b3CreateArena( 64 * 1024 );
	uint32_t rng = 0x51A7F00Du;
	int compared = 0;

	for ( int trial = 0; trial < 200; ++trial )
	{
		float hx = 0.06f + 0.28f * ( (float)( VoxelRand( &rng ) & 1023u ) / 1023.0f );
		float hy = 0.06f + 0.28f * ( (float)( VoxelRand( &rng ) & 1023u ) / 1023.0f );
		float hz = 0.06f + 0.28f * ( (float)( VoxelRand( &rng ) & 1023u ) / 1023.0f );
		b3BoxHull boxHull = b3MakeBoxHull( hx, hy, hz );

		b3Vec3 c, h;
		b3Matrix3 r;
		ENSURE( b3IsOrthogonalBoxHull( &boxHull.base, &c, &h, &r ) );
		ENSURE( b3Length( c ) < 1.0e-5f );
		ENSURE( fabsf( h.x - hx ) < 1.0e-5f && fabsf( h.y - hy ) < 1.0e-5f && fabsf( h.z - hz ) < 1.0e-5f );

		b3Transform xf;
		if ( trial < 40 )
		{
			// Exercise axis-aligned resting face, stair-step, and seam poses.
			int mode = trial % 4;
			xf.q = b3Quat_identity;
			if ( mode == 0 ) xf.p = (b3Vec3){ 0.8f, 0.4f + hy - 0.002f, 0.8f };
			else if ( mode == 1 ) xf.p = (b3Vec3){ 1.0f, 0.7f + hy - 0.002f, 1.2f };
			else if ( mode == 2 ) xf.p = (b3Vec3){ 0.71f, 0.55f, 1.15f };
			else xf.p = (b3Vec3){ 1.2f, 0.4f + hy - 0.001f, 1.1f };
		}
		else
		{
			float ax = 2.0f * ( (float)( VoxelRand( &rng ) & 1023u ) / 1023.0f ) - 1.0f;
			float ay = 2.0f * ( (float)( VoxelRand( &rng ) & 1023u ) / 1023.0f ) - 1.0f;
			float az = 2.0f * ( (float)( VoxelRand( &rng ) & 1023u ) / 1023.0f ) - 1.0f;
			float al = sqrtf( ax * ax + ay * ay + az * az );
			b3Vec3 axis = al > 1.0e-4f ? (b3Vec3){ ax / al, ay / al, az / al } : (b3Vec3){ 0.0f, 1.0f, 0.0f };
			float angle = 3.14159265f * ( (float)( VoxelRand( &rng ) & 1023u ) / 1023.0f );
			xf.q = b3MakeQuatFromAxisAngle( axis, angle );
			xf.p = (b3Vec3){
				0.3f + 1.8f * ( (float)( VoxelRand( &rng ) & 1023u ) / 1023.0f ),
				0.32f + 0.55f * ( (float)( VoxelRand( &rng ) & 1023u ) / 1023.0f ),
				0.3f + 1.8f * ( (float)( VoxelRand( &rng ) & 1023u ) / 1023.0f ),
			};
		}

		b3Arena loopArena = arena;
		b3VoxelCandList boxList = {
			.arena = &loopArena,
			.items = (b3VoxelCandManifold*)b3Bump( &loopArena, B3_VOXEL_INITIAL_CAND_CAP * (int)sizeof( b3VoxelCandManifold ) ),
			.count = 0,
			.capacity = B3_VOXEL_INITIAL_CAND_CAP,
		};
		b3VoxelCandList genList = {
			.arena = &loopArena,
			.items = (b3VoxelCandManifold*)b3Bump( &loopArena, B3_VOXEL_INITIAL_CAND_CAP * (int)sizeof( b3VoxelCandManifold ) ),
			.count = 0,
			.capacity = B3_VOXEL_INITIAL_CAND_CAP,
		};

		b3GatherVoxelHullCandidates( &boxList, terrain, &boxHull.base, xf, B3_SPECULATIVE_DISTANCE, B3_LINEAR_SLOP );
		b3GatherVoxelHullCandidatesGeneral( &genList, terrain, &boxHull.base, xf, B3_SPECULATIVE_DISTANCE, B3_LINEAR_SLOP );

		ENSURE( boxList.count == genList.count );
		compared += boxList.count;
		for ( int i = 0; i < boxList.count; ++i )
		{
			const b3VoxelCandManifold* a = boxList.items + i;
			const b3VoxelCandManifold* b = genList.items + i;
			ENSURE( a->faceCode == b->faceCode );
			ENSURE( a->sliceIndex == b->sliceIndex );
			ENSURE( a->fromHullFace == b->fromHullFace );
			ENSURE( a->pointCount == b->pointCount );
			ENSURE( b3Distance( a->normal, b->normal ) < 1.0e-5f );
			for ( int k = 0; k < a->pointCount; ++k )
			{
				ENSURE( b3Distance( a->points[k].point, b->points[k].point ) < 1.0e-4f );
				ENSURE( fabsf( a->points[k].separation - b->points[k].separation ) < 1.0e-4f );
				ENSURE( a->points[k].triangleIndex == b->points[k].triangleIndex );
			}
		}
		b3ArenaSync( &loopArena );
	}

	ENSURE( compared >= 50 );
	b3DestroyArena( &arena );
	b3DestroyVoxelData( terrain );
	return 0;
}

static int TestThinVoxelSlabToiStopsOnThinRoof( void )
{
	b3WorldDef wdef = b3DefaultWorldDef();
	wdef.gravity = (b3Vec3){ 0.0f, -9.81f, 0.0f };
	b3WorldId worldId = b3CreateWorld( &wdef );

	// 1-cell (0.10 m) thick static roof at y = [1.0, 1.1].
	b3VoxelDef roofDef = b3DefaultVoxelDef();
	roofDef.cellSize = 0.1f;
	roofDef.cellCountX = 24;
	roofDef.cellCountY = 1;
	roofDef.cellCountZ = 24;
	roofDef.origin = (b3Vec3){ -1.2f, 1.0f, -1.2f };
	b3VoxelData* roofData = b3CreateVoxelData( &roofDef );
	b3VoxelData_FillBox( roofData, 0, 0, 0, 24, 1, 24, true );

	b3BodyDef roofBodyDef = b3DefaultBodyDef();
	b3BodyId roofBody = b3CreateBody( worldId, &roofBodyDef );
	b3ShapeDef roofShapeDef = b3DefaultShapeDef();
	b3CreateVoxelShape( roofBody, &roofShapeDef, roofData );
	b3DestroyVoxelData( roofData );

	// 1-cell (0.10 m) thick dynamic slab (4x1x4 = 16 cells, fillRatio=1.0, minExtent=0.10) dropping at 28 m/s.
	b3VoxelDef slabDef = b3DefaultVoxelDef();
	slabDef.cellSize = 0.1f;
	slabDef.cellCountX = 4;
	slabDef.cellCountY = 1;
	slabDef.cellCountZ = 4;
	slabDef.origin = (b3Vec3){ -0.2f, -0.05f, -0.2f };
	b3VoxelData* slabData = b3CreateVoxelData( &slabDef );
	b3VoxelData_FillBox( slabData, 0, 0, 0, 4, 1, 4, true );

	b3BodyDef slabBodyDef = b3DefaultBodyDef();
	slabBodyDef.type = b3_dynamicBody;
	slabBodyDef.position = (b3Pos){ 0.0, 1.35, 0.0 };
	slabBodyDef.linearVelocity = (b3Vec3){ 0.0f, -28.0f, 0.0f };
	b3BodyId slabBody = b3CreateBody( worldId, &slabBodyDef );
	b3ShapeDef slabShapeDef = b3DefaultShapeDef();
	slabShapeDef.density = 2.0f;
	b3CreateVoxelShape( slabBody, &slabShapeDef, slabData );
	b3DestroyVoxelData( slabData );

	// Multi-brick 0.6 m L-tree (> 64 cells, minExtent > 0.15 m) must skip thin-slab CCD.
	b3VoxelDef treeDef = b3DefaultVoxelDef();
	treeDef.cellSize = 0.1f;
	treeDef.cellCountX = 12;
	treeDef.cellCountY = 6;
	treeDef.cellCountZ = 6;
	treeDef.origin = (b3Vec3){ -0.6f, -0.3f, -0.3f };
	b3VoxelData* treeData = b3CreateVoxelData( &treeDef );
	b3VoxelBox lBoxes[] = {
		{ 0, 0, 0, 6, 6, 6, 1, 0 },
		{ 6, 0, 0, 12, 2, 6, 1, 0 },
	};
	b3VoxelData_FillBoxes( treeData, lBoxes, 2 );

	b3BodyDef treeBodyDef = b3DefaultBodyDef();
	treeBodyDef.type = b3_dynamicBody;
	treeBodyDef.position = (b3Pos){ 0.8, 1.6, 0.0 };
	treeBodyDef.linearVelocity = (b3Vec3){ 0.0f, -28.0f, 0.0f };
	b3BodyId treeBody = b3CreateBody( worldId, &treeBodyDef );
	b3ShapeDef treeShapeDef = b3DefaultShapeDef();
	treeShapeDef.density = 2.0f;
	b3CreateVoxelShape( treeBody, &treeShapeDef, treeData );
	b3DestroyVoxelData( treeData );

	b3World* world = b3GetWorldFromId( worldId );
	bool slabHadToi = false;
	bool treeHadToi = false;
	for ( int step = 0; step < 36; ++step )
	{
		b3World_Step( worldId, 1.0f / 72.0f, 4 );
		b3Body* sb = b3Array_Get( world->bodies, slabBody.index1 - 1 );
		b3BodySim* sSim = b3GetBodySim( world, sb );
		if ( sSim->flags & b3_hadTimeOfImpact )
		{
			slabHadToi = true;
		}
		b3Body* tb = b3Array_Get( world->bodies, treeBody.index1 - 1 );
		b3BodySim* tSim = b3GetBodySim( world, tb );
		if ( tSim->flags & b3_hadTimeOfImpact )
		{
			treeHadToi = true;
		}

		// Thin slab bottom (y - 0.05) must never tunnel beneath roof top (1.10) with tolerance.
		b3Pos sp = b3Body_GetPosition( slabBody );
		ENSURE( sp.y >= 1.08 );
	}
	ENSURE( slabHadToi );
	ENSURE( !treeHadToi );

	b3DestroyWorld( worldId );
	return 0;
}

static int TestCapsuleVsVoxelAnalytical( void )
{
	// 1-cell (0.10 m) thin floor at y = [0.7, 0.8].
	b3VoxelDef floorDef = b3DefaultVoxelDef();
	floorDef.cellSize = 0.1f;
	floorDef.cellCountX = 64;
	floorDef.cellCountY = 16;
	floorDef.cellCountZ = 64;
	b3VoxelData* floorData = b3CreateVoxelData( &floorDef );
	b3VoxelData_FillBox( floorData, 0, 7, 0, 64, 8, 64, true );
	const float floorTop = 0.8f;

	// 1. Deep-centerline tilted & nose-down capsules (depth > radius) must emit +Y contacts (zero dead zone).
	const float anglesDeg[] = { 30.0f, 55.0f, 85.0f, 90.0f };
	const float depths[] = { 0.001f, 0.018f, 0.045f };
	const struct
	{
		float len;
		float r;
	} sizes[] = {
		{ 0.110f, 0.0050f },
		{ 0.115f, 0.0075f },
		{ 0.400f, 0.0350f },
		{ 1.435f, 0.0173f },
		{ 1.824f, 0.0205f },
	};
	for ( int si = 0; si < ARRAY_COUNT( sizes ); ++si )
	{
		float halfSeg = 0.5f * ( sizes[si].len - 2.0f * sizes[si].r );
		b3Shape capShape = { 0 };
		capShape.type = b3_capsuleShape;
		capShape.capsule.center1 = (b3Vec3){ 0.0f, 0.0f, -halfSeg };
		capShape.capsule.center2 = (b3Vec3){ 0.0f, 0.0f, halfSeg };
		capShape.capsule.radius = sizes[si].r;

		for ( int ai = 0; ai < ARRAY_COUNT( anglesDeg ); ++ai )
		{
			float rad = -anglesDeg[ai] * ( 3.14159265f / 180.0f );
			b3Quat q = b3MakeQuatFromAxisAngle( (b3Vec3){ 1.0f, 0.0f, 0.0f }, rad );
			float endY = b3RotateVector( q, capShape.capsule.center1 ).y;
			for ( int di = 0; di < ARRAY_COUNT( depths ); ++di )
			{
				b3Transform xf = {
					.p = { 3.2f, floorTop - depths[di] - endY, 3.2f },
					.q = q,
				};
				b3Manifold ms[B3_MAX_MANIFOLDS];
				int mc = b3CollideVoxelAndShape( ms, B3_MAX_MANIFOLDS, floorData, &capShape, xf, true );
				if ( mc < 1 || ms[0].pointCount < 1 || ms[0].normal.y <= 0.99f )
				{
					printf( "  fail si=%d angle=%.0f depth=%.3f mc=%d pc=%d n=(%.3f,%.3f,%.3f) sep=%.4f\n",
							si, anglesDeg[ai], depths[di], mc, mc > 0 ? ms[0].pointCount : 0,
							mc > 0 ? ms[0].normal.x : 0.0f, mc > 0 ? ms[0].normal.y : 0.0f,
							mc > 0 ? ms[0].normal.z : 0.0f,
							( mc > 0 && ms[0].pointCount > 0 ) ? ms[0].points[0].separation : 0.0f );
				}
				ENSURE( mc >= 1 );
				ENSURE( ms[0].pointCount >= 1 );
				ENSURE( ms[0].normal.y > 0.99f );
				ENSURE( ms[0].points[0].separation <= -( depths[di] + sizes[si].r ) + 1.0e-3f );
			}
		}
	}

	// 2. Continuous tilt sweep across 2.86 degrees: no 2-pt -> 1-pt cliff while upper endpoint < specDist,
	//    and all 2-point horizontal manifolds carry distinct featureIds.
	{
		float halfSeg = 0.08f;
		float r = 0.015f;
		b3Shape capShape = { 0 };
		capShape.type = b3_capsuleShape;
		capShape.capsule.center1 = (b3Vec3){ -halfSeg, 0.0f, 0.0f };
		capShape.capsule.center2 = (b3Vec3){ halfSeg, 0.0f, 0.0f };
		capShape.capsule.radius = r;

		const float sweepDeg[] = { 0.0f, 1.0f, 2.5f, 2.85f, 2.87f, 3.5f, 5.0f, 6.5f };
		int prevPts = 2;
		for ( int i = 0; i < ARRAY_COUNT( sweepDeg ); ++i )
		{
			float rad = sweepDeg[i] * ( 3.14159265f / 180.0f );
			b3Quat q = b3MakeQuatFromAxisAngle( (b3Vec3){ 0.0f, 0.0f, 1.0f }, rad );
			float lowY = b3RotateVector( q, capShape.capsule.center1 ).y;
			b3Transform xf = {
				.p = { 3.2f, floorTop + r - 0.002f - lowY, 3.2f },
				.q = q,
			};
			b3Manifold ms[B3_MAX_MANIFOLDS];
			int mc = b3CollideVoxelAndShape( ms, B3_MAX_MANIFOLDS, floorData, &capShape, xf, true );
			ENSURE( mc == 1 );
			int pc = ms[0].pointCount;
			float highSep = ( b3TransformPoint( xf, capShape.capsule.center2 ).y - floorTop ) - r;
			if ( highSep < B3_SPECULATIVE_DISTANCE - 1.0e-4f )
			{
				ENSURE( pc == 2 );
				ENSURE( ms[0].points[0].featureId != ms[0].points[1].featureId );
			}
			ENSURE( pc <= prevPts );
			prevPts = pc;
		}
	}

	// 3. Dynamic nose-down drop at 36 Hz and 72 Hz onto the 1-cell thin floor (no tunneling, settles).
	const float rates[] = { 36.0f, 72.0f };
	for ( int ri = 0; ri < ARRAY_COUNT( rates ); ++ri )
	{
		float dt = 1.0f / rates[ri];
		int steps = (int)( rates[ri] * 2.0f );
		b3WorldDef wd = b3DefaultWorldDef();
		wd.gravity = (b3Vec3){ 0.0f, -9.81f, 0.0f };
		b3WorldId w = b3CreateWorld( &wd );
		b3BodyDef sb = b3DefaultBodyDef();
		b3BodyId g = b3CreateBody( w, &sb );
		b3ShapeDef sd = b3DefaultShapeDef();
		sd.baseMaterial.friction = 0.9f;
		b3CreateVoxelShape( g, &sd, floorData );

		b3BodyId bodies[ARRAY_COUNT( sizes )];
		float halfSegs[ARRAY_COUNT( sizes )];
		for ( int si = 0; si < ARRAY_COUNT( sizes ); ++si )
		{
			halfSegs[si] = 0.5f * ( sizes[si].len - 2.0f * sizes[si].r );
			b3BodyDef db = b3DefaultBodyDef();
			db.type = b3_dynamicBody;
			db.position = (b3Pos){ 1.2 + (double)si * 0.9, floorTop + halfSegs[si] + 0.65, 3.2 };
			db.rotation = b3MakeQuatFromAxisAngle( (b3Vec3){ 1.0f, 0.0f, 0.0f }, -1.1f );
			db.linearVelocity = (b3Vec3){ 0.5f, -8.5f, 0.0f };
			bodies[si] = b3CreateBody( w, &db );
			b3ShapeDef csd = b3DefaultShapeDef();
			csd.density = 1.0f;
			csd.baseMaterial.friction = 0.9f;
			b3Capsule cap = { { 0.0f, 0.0f, -halfSegs[si] }, { 0.0f, 0.0f, halfSegs[si] }, sizes[si].r };
			b3CreateCapsuleShape( bodies[si], &csd, &cap );
		}
		for ( int s = 0; s < steps; ++s )
		{
			b3World_Step( w, dt, 4 );
		}
		for ( int si = 0; si < ARRAY_COUNT( sizes ); ++si )
		{
			b3Pos p = b3Body_GetPosition( bodies[si] );
			b3Quat q = b3Body_GetRotation( bodies[si] );
			b3Vec3 v = b3Body_GetLinearVelocity( bodies[si] );
			double tipY = p.y + (double)b3RotateVector( q, (b3Vec3){ 0.0f, 0.0f, -halfSegs[si] } ).y - sizes[si].r;
			if ( p.y < floorTop - 0.02 || tipY < floorTop - 0.025 || b3AbsFloat( v.y ) >= 0.08f || b3Length( v ) >= 0.6f )
			{
				printf( "  drop fail rate=%.0f si=%d p=(%.3f,%.3f,%.3f) tipY=%.4f v=(%.3f,%.3f,%.3f)\n",
						rates[ri], si, p.x, p.y, p.z, tipY, v.x, v.y, v.z );
			}
			ENSURE( p.y >= floorTop - 0.02 );
			ENSURE( tipY >= floorTop - 0.025 );
			// True analytical cylinders roll freely on zero-rolling-resistance floors;
			// verify no tunneling through the 1-cell floor and vertical settling.
			ENSURE( b3AbsFloat( v.y ) < 0.08f );
			ENSURE( b3Length( v ) < 0.6f );
		}
		b3DestroyWorld( w );
	}

	// 4. 27-degree wedge/hasp contact preserves full spherical cap radius (0% facet loss).
	{
		b3BoxHull hasp = b3MakeBoxHull( 0.08f, 0.02f, 0.08f );
		b3Quat haspRot = b3MakeQuatFromAxisAngle( (b3Vec3){ 1.0f, 0.0f, 0.0f }, 27.0f * ( 3.14159265f / 180.0f ) );
		b3Vec3 n = b3RotateVector( haspRot, (b3Vec3){ 0.0f, 1.0f, 0.0f } );
		float r = 0.032f;
		b3Vec3 pStart = b3MulSV( 0.02f + r - 0.002f, n );
		b3Capsule cap = { pStart, b3MulAdd( pStart, 0.10f, n ), r };
		b3Transform xfHasp = { .p = b3Vec3_zero, .q = haspRot };
		b3LocalManifoldPoint mPts[B3_MAX_MANIFOLD_POINTS] = { 0 };
		b3LocalManifold m = { .points = mPts };
		b3SimplexCache cache = { 0 };
		b3CollideHullAndCapsule( &m, B3_MAX_MANIFOLD_POINTS, &hasp.base, &cap, b3InvertTransform( xfHasp ), &cache );
		ENSURE( m.pointCount >= 1 );
		ENSURE_SMALL( m.points[0].separation - ( -0.002f ), 5.0e-4f );
	}

	// 5. Seam sliding across a 4-slab corner (halos synced): zero vertical pop/snag.
	{
		b3WorldDef wd = b3DefaultWorldDef();
		wd.gravity = (b3Vec3){ 0.0f, -9.81f, 0.0f };
		b3WorldId w = b3CreateWorld( &wd );
		b3ShapeDef sd = b3DefaultShapeDef();
		sd.baseMaterial.friction = 0.0f;

		for ( int sz = 0; sz < 2; ++sz )
		{
			for ( int sx = 0; sx < 2; ++sx )
			{
				b3VoxelDef def = b3DefaultVoxelDef();
				def.cellSize = 0.1f;
				def.cellCountX = 32;
				def.cellCountY = 16;
				def.cellCountZ = 32;
				b3VoxelData* slab = b3CreateVoxelData( &def );
				b3VoxelBox fill = { -1, 7, -1, 33, 8, 33, 1, 0 };
				b3VoxelData_FillBoxes( slab, &fill, 1 );
				b3BodyDef sb = b3DefaultBodyDef();
				sb.position = (b3Pos){ (double)sx * 3.2, 0.0, (double)sz * 3.2 };
				b3BodyId b = b3CreateBody( w, &sb );
				b3CreateVoxelShape( b, &sd, slab );
				b3DestroyVoxelData( slab );
			}
		}

		const float speeds[] = { 2.0f, 8.0f, 20.0f };
		float maxAbsVy = 0.0f;
		for ( int sp = 0; sp < ARRAY_COUNT( speeds ); ++sp )
		{
			float r = 0.0205f;
			b3BodyDef db = b3DefaultBodyDef();
			db.type = b3_dynamicBody;
			db.position = (b3Pos){ 1.8, floorTop + r, 1.8 };
			db.linearVelocity = (b3Vec3){ speeds[sp], 0.0f, speeds[sp] };
			db.rotation = b3MakeQuatFromAxisAngle( (b3Vec3){ 0.0f, 1.0f, 0.0f }, 0.785f );
			b3BodyId b = b3CreateBody( w, &db );
			b3ShapeDef csd = b3DefaultShapeDef();
			csd.density = 1.0f;
			csd.baseMaterial.friction = 0.0f;
			b3Capsule cap = { { -0.45f, 0.0f, 0.0f }, { 0.45f, 0.0f, 0.0f }, r };
			b3CreateCapsuleShape( b, &csd, &cap );
			for ( int step = 0; step < 30; ++step )
			{
				b3World_Step( w, 1.0f / 60.0f, 4 );
				b3Pos bp = b3Body_GetPosition( b );
				float vy = b3AbsFloat( b3Body_GetLinearVelocity( b ).y );
				if ( bp.x < 5.8 && bp.z < 5.8 && vy > maxAbsVy )
				{
					maxAbsVy = vy;
					if ( vy >= 0.005f )
					{
						printf( "  seam pop speed=%.0f step=%d p=(%.3f,%.3f,%.3f) vy=%.5f\n",
								speeds[sp], step, bp.x, bp.y, bp.z, vy );
					}
				}
			}
			b3DestroyBody( b );
		}
		ENSURE( maxAbsVy < 0.005f );
		b3DestroyWorld( w );
	}

	// 6. Deep-burial 3-point [c1, mid, c2] escape for a long spear capsule whose tip is buried
	//    inside a BRICK_FULL interior brick while midpoint sits in air.
	{
		b3VoxelDef blockDef = b3DefaultVoxelDef();
		blockDef.cellSize = 0.1f;
		blockDef.cellCountX = 24;
		blockDef.cellCountY = 24;
		blockDef.cellCountZ = 24;
		b3VoxelData* block = b3CreateVoxelData( &blockDef );
		b3VoxelData_FillBox( block, 0, 0, 0, 24, 24, 24, true );

		// Make interior brick (1,1,1) surrounded by solid bricks (surfaceBrickCount == 0 inside),
		// with center1 at (1.2, 1.2, 1.2) buried inside BRICK_FULL while center2 extends to y = 3.0 (air).
		b3Shape spear = { 0 };
		spear.type = b3_capsuleShape;
		spear.capsule.center1 = (b3Vec3){ 0.0f, -0.90f, 0.0f };
		spear.capsule.center2 = (b3Vec3){ 0.0f, 0.90f, 0.0f };
		spear.capsule.radius = 0.0205f;
		b3Transform xf = { .p = { 1.2f, 2.0f, 1.2f }, .q = b3Quat_identity };
		// Test via a solid interior slab with halo-shielded faces near c1 AND a distant exposed
		// surface brick elsewhere (surfaceBrickCount > 0) so b3VoxelHasContactCandidateInBox's
		// !hasCand && hasSolid capsule endpoint fallback is actually exercised in both
		// physics_world.c and b3ComputeVoxelManifolds.
		b3VoxelDef haloBlockDef = b3DefaultVoxelDef();
		haloBlockDef.cellSize = 0.1f;
		haloBlockDef.cellCountX = 24;
		haloBlockDef.cellCountY = 24;
		haloBlockDef.cellCountZ = 24;
		b3VoxelData* haloBlock = b3CreateVoxelData( &haloBlockDef );
		b3VoxelBox fillAll = { -1, -1, -1, 25, 25, 25, 1, 0 };
		b3VoxelData_FillBoxes( haloBlock, &fillAll, 1 );
		b3VoxelEdit cavities[2] = { { 0, 0, 0, 0, 0 }, { 23, 23, 23, 0, 0 } };
		b3VoxelData_SetCells( haloBlock, cavities, 2 );
		// Corner bricks (0,0,0) and (2,2,2) become pool bricks with 3 conservative FULL neighbors
		// each (8 surface bricks total); tightLocalAABB spans the full (0..2.4)^3 domain, while
		// brick (0,2,0) containing c1 remains an interior non-surface BRICK_FULL brick.
		ENSURE( haloBlock->surfaceBrickCount > 0 && haloBlock->surfaceBrickCount <= 8 );
		ENSURE( haloBlock->tightLocalAABB.lowerBound.x <= 1.0e-5f && haloBlock->tightLocalAABB.upperBound.x >= 2.399f );
		ENSURE( !b3VoxelBitTest( haloBlock->surfaceBricks, b3VoxelBrickBitIndex( haloBlock, 0, 2, 0 ) ) );

		b3Transform buriedXf = { .p = { 0.4f, 2.7f, 0.4f }, .q = b3Quat_identity };
		// c1 = (0.4, 1.8, 0.4) buried inside BRICK_FULL (0,2,0); mid = (0.4, 2.7, 0.4) in air; c2 = (0.4, 3.6, 0.4) in air.
		b3Manifold ms[B3_MAX_MANIFOLDS];
		int mc = b3CollideVoxelAndShape( ms, B3_MAX_MANIFOLDS, haloBlock, &spear, buriedXf, true );
		ENSURE( mc == 1 );
		ENSURE( ms[0].pointCount == 1 );
		ENSURE( ms[0].points[0].separation < -0.5f );

		// Also verify b3World_Step + b3ComputeVoxelManifolds in zero-G do not early-reject the buried
		// tip when midpoint is in air, proving real escape contact generation and escape velocity.
		b3WorldDef wd = b3DefaultWorldDef();
		wd.gravity = b3Vec3_zero;
		b3WorldId w = b3CreateWorld( &wd );
		b3BodyDef sb = b3DefaultBodyDef();
		b3BodyId gb = b3CreateBody( w, &sb );
		b3ShapeDef sd = b3DefaultShapeDef();
		b3CreateVoxelShape( gb, &sd, haloBlock );
		b3BodyDef db = b3DefaultBodyDef();
		db.type = b3_dynamicBody;
		db.position = (b3Pos){ 0.4, 2.7, 0.4 };
		b3BodyId cb = b3CreateBody( w, &db );
		b3ShapeDef csd = b3DefaultShapeDef();
		csd.density = 1.0f;
		b3CreateCapsuleShape( cb, &csd, &spear.capsule );
		b3World_Step( w, 1.0f / 60.0f, 1 );
		b3ContactData cd[4];
		ENSURE( b3Body_GetContactData( cb, cd, 4 ) == 1 );
		ENSURE( cd[0].manifoldCount == 1 );
		b3Pos afterP = b3Body_GetPosition( cb );
		double dx = (double)afterP.x - 0.4;
		double dy = (double)afterP.y - 2.7;
		double dz = (double)afterP.z - 0.4;
		double moved = sqrt( dx * dx + dy * dy + dz * dz );
		ENSURE( moved > 0.005 || b3Length( b3Body_GetLinearVelocity( cb ) ) > 0.01f );
		b3DestroyWorld( w );

		// 7. b3ShapeCastVoxel t == 0 reports tip's overlapping cell (15, 7, 10), not centroid's air cell (15, 16, 10).
		b3Vec3 tipPts[2] = { { 1.55f, 0.78f, 1.05f }, { 1.55f, 2.58f, 1.05f } };
		b3ShapeCastInput castIn = { 0 };
		castIn.proxy = (b3ShapeProxy){ tipPts, 2, 0.0205f };
		castIn.translation = (b3Vec3){ 0.0f, -0.5f, 0.0f };
		castIn.maxFraction = 1.0f;
		b3CastOutput castOut = b3ShapeCastVoxel( floorData, &castIn );
		ENSURE( castOut.hit );
		ENSURE( castOut.fraction == 0.0f );
		int ox = -1, oy = -1, oz = -1, ofc = -1;
		ENSURE( b3UnpackVoxelHit( floorData, castOut.triangleIndex, &ox, &oy, &oz, &ofc ) );
		ENSURE( ox == 15 && oy == 7 && oz == 10 );
		ENSURE( castOut.point.y <= 0.81f );

		B3_UNUSED( xf );
		b3DestroyVoxelData( haloBlock );
		b3DestroyVoxelData( block );
	}

	// 8. b3VoxelTimeOfImpact stops a fast nose-down capsule starting in speculative tip touch against 1-cell floor.
	{
		b3Shape spear = { 0 };
		spear.type = b3_capsuleShape;
		spear.capsule.center1 = (b3Vec3){ 0.0f, -0.89f, 0.0f };
		spear.capsule.center2 = (b3Vec3){ 0.0f, 0.89f, 0.0f };
		spear.capsule.radius = 0.0205f;
		b3Sweep sweepA = { b3Vec3_zero, b3Vec3_zero, b3Vec3_zero, b3Quat_identity, b3Quat_identity };
		// Tip center starts at y = 0.822 (2 mm speculative gap above floorTop = 0.80), moving -0.50 m down.
		b3Sweep sweepB = { b3Vec3_zero, { 3.2f, 0.822f + 0.89f, 3.2f }, { 3.2f, 0.822f + 0.89f - 0.50f, 3.2f },
						   b3Quat_identity, b3Quat_identity };
		b3TOIOutput toi = b3VoxelTimeOfImpact( floorData, &spear, &sweepA, &sweepB, 1.0f );
		ENSURE( toi.fraction < 1.0f );
		ENSURE( toi.point.y >= floorTop - 0.01f );
	}

	// 9. Capsule vs dynamic b3_voxelShape (falling log).
	{
		b3WorldDef wd = b3DefaultWorldDef();
		wd.gravity = (b3Vec3){ 0.0f, -9.81f, 0.0f };
		b3WorldId w = b3CreateWorld( &wd );
		b3BodyDef sb = b3DefaultBodyDef();
		b3BodyId g = b3CreateBody( w, &sb );
		b3ShapeDef sd = b3DefaultShapeDef();
		b3CreateVoxelShape( g, &sd, floorData );

		b3VoxelDef logDef = b3DefaultVoxelDef();
		logDef.cellSize = 0.1f;
		logDef.cellCountX = 8;
		logDef.cellCountY = 4;
		logDef.cellCountZ = 20;
		logDef.origin = (b3Vec3){ -0.4f, -0.2f, -1.0f };
		b3VoxelData* logData = b3CreateVoxelData( &logDef );
		b3VoxelData_FillBox( logData, 0, 0, 0, 8, 4, 20, true );
		b3BodyDef lb = b3DefaultBodyDef();
		lb.type = b3_dynamicBody;
		lb.position = (b3Pos){ 3.2, floorTop + 0.2, 3.2 };
		b3BodyId logBody = b3CreateBody( w, &lb );
		b3ShapeDef lsd = b3DefaultShapeDef();
		lsd.density = 500.0f;
		b3CreateVoxelShape( logBody, &lsd, logData );
		b3DestroyVoxelData( logData );

		b3BodyDef cb = b3DefaultBodyDef();
		cb.type = b3_dynamicBody;
		cb.position = (b3Pos){ 3.2, floorTop + 0.85, 3.2 };
		cb.rotation = b3MakeQuatFromAxisAngle( (b3Vec3){ 1.0f, 0.0f, 0.0f }, 0.35f );
		b3BodyId capBody = b3CreateBody( w, &cb );
		b3ShapeDef csd = b3DefaultShapeDef();
		csd.density = 2.0f;
		b3Capsule cap = { { 0.0f, 0.0f, -0.55f }, { 0.0f, 0.0f, 0.55f }, 0.02f };
		b3CreateCapsuleShape( capBody, &csd, &cap );

		for ( int s = 0; s < 120; ++s )
		{
			b3World_Step( w, 1.0f / 60.0f, 4 );
		}
		b3Pos cp = b3Body_GetPosition( capBody );
		b3Pos lp = b3Body_GetPosition( logBody );
		ENSURE( cp.y >= lp.y + 0.18 );
		b3DestroyWorld( w );
	}

	// 10. Exhaustive overhang sweep across cliff edge, 1-cell thin roof edge, and stair step:
	//     zero mutual-yield mc == 0 holes for any intersecting capsule pose (6,000+ poses).
	{
		b3VoxelDef ovDef = b3DefaultVoxelDef();
		ovDef.cellSize = 0.1f;
		ovDef.cellCountX = 24;
		ovDef.cellCountY = 16;
		ovDef.cellCountZ = 24;
		b3VoxelData* ovData = b3CreateVoxelData( &ovDef );
		b3VoxelBox ovBoxes[2] = {
			{ 4, 7, 4, 14, 8, 20, 1, 0 }, // 1-cell thin roof/cliff slab x=[0.4..1.4], y=[0.7..0.8], z=[0.4..2.0]
			{ 4, 8, 4, 10, 9, 20, 1, 0 }, // 1-cell stair step on x=[0.4..1.0], y=[0.8..0.9]
		};
		b3VoxelData_FillBoxes( ovData, ovBoxes, 2 );

		const float xs[] = { 0.36f, 0.38f, 0.40f, 0.42f, 0.96f, 0.98f, 1.00f, 1.02f, 1.36f, 1.38f, 1.40f, 1.42f };
		const float ys[] = { 0.68f, 0.72f, 0.75f, 0.78f, 0.80f, 0.83f, 0.87f, 0.90f };
		const float pitches[] = { -75.0f, -45.0f, -15.0f, 0.0f, 15.0f, 45.0f, 75.0f };
		const float yaws[] = { 0.0f, 30.0f, 60.0f, 90.0f };
		const float radii[] = { 0.005f, 0.0205f, 0.035f };
		int checked = 0;
		int holes = 0;
		b3AABB roofBox = { { 0.4f, 0.7f, 0.4f }, { 1.4f, 0.8f, 2.0f } };
		b3AABB stepBox = { { 0.4f, 0.8f, 0.4f }, { 1.0f, 0.9f, 2.0f } };
		for ( int ri = 0; ri < ARRAY_COUNT( radii ); ++ri )
		{
			float r = radii[ri];
			float halfSeg = ( ri == 0 ) ? 0.05f : 0.25f;
			b3Shape capShape = { 0 };
			capShape.type = b3_capsuleShape;
			capShape.capsule = (b3Capsule){ { -halfSeg, 0.0f, 0.0f }, { halfSeg, 0.0f, 0.0f }, r };
			for ( int xi = 0; xi < ARRAY_COUNT( xs ); ++xi )
			{
				for ( int yi = 0; yi < ARRAY_COUNT( ys ); ++yi )
				{
					for ( int pi = 0; pi < ARRAY_COUNT( pitches ); ++pi )
					{
						for ( int wi = 0; wi < ARRAY_COUNT( yaws ); ++wi )
						{
							b3Quat qz = b3MakeQuatFromAxisAngle( (b3Vec3){ 0.0f, 0.0f, 1.0f }, pitches[pi] * 0.0174532925f );
							b3Quat qy = b3MakeQuatFromAxisAngle( (b3Vec3){ 0.0f, 1.0f, 0.0f }, yaws[wi] * 0.0174532925f );
							b3Transform xf = { .p = { xs[xi], ys[yi], 1.2f }, .q = b3MulQuat( qy, qz ) };
							b3Vec3 c1 = b3TransformPoint( xf, capShape.capsule.center1 );
							b3Vec3 c2 = b3TransformPoint( xf, capShape.capsule.center2 );
							b3Vec3 sPt, bPt;
							float dRoof = b3VoxelSegmentToAABB( c1, c2, roofBox, &sPt, &bPt );
							float dStep = b3VoxelSegmentToAABB( c1, c2, stepBox, &sPt, &bPt );
							if ( b3MinFloat( dRoof, dStep ) > r - 1.0e-3f )
							{
								continue;
							}
							checked++;
							b3Manifold ms[B3_MAX_MANIFOLDS];
							int mc = b3CollideVoxelAndShape( ms, B3_MAX_MANIFOLDS, ovData, &capShape, xf, true );
							if ( mc == 0 )
							{
								if ( holes < 5 )
								{
									printf( "  overhang hole r=%.3f p=(%.2f,%.2f,1.2) pitch=%.0f yaw=%.0f dR=%.4f dS=%.4f\n",
											r, xs[xi], ys[yi], pitches[pi], yaws[wi], dRoof, dStep );
								}
								holes++;
							}
						}
					}
				}
			}
		}
		ENSURE( checked > 4000 );
		ENSURE( holes == 0 );
		b3DestroyVoxelData( ovData );
	}

	// 11. Doorway lintel underside: capsule in air below a 1-cell lintel brushing wall corner
	//     must never emit a phantom deep +Y contact pushing up through the lintel.
	{
		b3VoxelDef dDef = b3DefaultVoxelDef();
		dDef.cellSize = 0.1f;
		dDef.cellCountX = 24;
		dDef.cellCountY = 24;
		dDef.cellCountZ = 24;
		b3VoxelData* dData = b3CreateVoxelData( &dDef );
		b3VoxelBox lintelBoxes[3] = {
			{ 4, 0, 8, 9, 12, 12, 1, 0 },  // left pillar
			{ 15, 0, 8, 20, 12, 12, 1, 0 }, // right pillar
			{ 4, 12, 8, 20, 13, 12, 1, 0 }, // 1-cell lintel y=[1.2..1.3], z=[0.8..1.2]
		};
		b3VoxelData_FillBoxes( dData, lintelBoxes, 3 );
		b3Shape capShape = { 0 };
		capShape.type = b3_capsuleShape;
		capShape.capsule = (b3Capsule){ { -0.25f, 0.0f, 0.0f }, { 0.25f, 0.0f, 0.0f }, 0.025f };
		// Positioned in open air beneath the lintel bottom (y=1.20) near its front face (z=1.20).
		for ( int i = 0; i < 9; ++i )
		{
			float y = 1.15f + (float)i * 0.005f;
			float z = 1.21f;
			b3Transform xf = {
				.p = { 1.2f, y, z },
				.q = b3MakeQuatFromAxisAngle( (b3Vec3){ 0.0f, 0.0f, 1.0f }, 0.25f ),
			};
			b3Manifold ms[B3_MAX_MANIFOLDS];
			int mc = b3CollideVoxelAndShape( ms, B3_MAX_MANIFOLDS, dData, &capShape, xf, true );
			for ( int mi = 0; mi < mc; ++mi )
			{
				ENSURE( ms[mi].normal.y < 0.5f );
				for ( int pi = 0; pi < ms[mi].pointCount; ++pi )
				{
					ENSURE( ms[mi].points[pi].separation > -0.06f );
				}
			}
		}
		b3DestroyVoxelData( dData );
	}

	// 12. Long spear approaching narrow 1-cell beam off-center (neither c1, mid, nor c2 inside beam) at 36 Hz.
	{
		b3VoxelDef bDef = b3DefaultVoxelDef();
		bDef.cellSize = 0.1f;
		bDef.cellCountX = 32;
		bDef.cellCountY = 16;
		bDef.cellCountZ = 32;
		b3VoxelData* beamData = b3CreateVoxelData( &bDef );
		b3VoxelBox beam = { 0, 7, 15, 32, 8, 16, 1, 0 }; // 1-cell x 1-cell beam at y=[0.7..0.8], z=[1.5..1.6]
		b3VoxelData_FillBoxes( beamData, &beam, 1 );

		b3Shape spear = { 0 };
		spear.type = b3_capsuleShape;
		spear.capsule = (b3Capsule){ { 0.0f, 0.0f, -0.89f }, { 0.0f, 0.0f, 0.89f }, 0.0205f };
		// Horizontal spear spanning z=[0.66..2.44] whose y=0.785 sits strictly below beam top (0.80)
		// with c1, mid (z=1.55? shift off-center by +0.35 so mid=1.90 is in air!) all outside the beam.
		b3Transform offCenter = { .p = { 1.6f, 0.785f, 1.90f }, .q = b3Quat_identity };
		b3Manifold ms[B3_MAX_MANIFOLDS];
		int mc = b3CollideVoxelAndShape( ms, B3_MAX_MANIFOLDS, beamData, &spear, offCenter, true );
		ENSURE( mc >= 1 );
		ENSURE( ms[0].normal.y > 0.99f );

		// Dynamic 36 Hz drop across the narrow beam off-center (fixed rotation so it stays horizontal
		// over the beam without teetering off): must stop on the beam and never tunnel below y=0.80.
		b3WorldDef wd = b3DefaultWorldDef();
		wd.gravity = (b3Vec3){ 0.0f, -9.81f, 0.0f };
		b3WorldId w = b3CreateWorld( &wd );
		b3BodyDef sb = b3DefaultBodyDef();
		b3BodyId gb = b3CreateBody( w, &sb );
		b3ShapeDef sd = b3DefaultShapeDef();
		b3CreateVoxelShape( gb, &sd, beamData );
		b3BodyDef db = b3DefaultBodyDef();
		db.type = b3_dynamicBody;
		db.fixedRotation = true;
		db.position = (b3Pos){ 1.6, 0.90, 1.90 };
		db.linearVelocity = (b3Vec3){ 0.0f, -4.0f, 0.0f };
		b3BodyId sbBody = b3CreateBody( w, &db );
		b3ShapeDef csd = b3DefaultShapeDef();
		csd.density = 1.0f;
		b3CreateCapsuleShape( sbBody, &csd, &spear.capsule );
		for ( int s = 0; s < 36; ++s )
		{
			b3World_Step( w, 1.0f / 36.0f, 4 );
			ENSURE( b3Body_GetPosition( sbBody ).y >= 0.80 );
		}
		// Free-rotating off-center spear must still catch the beam and arrest downward speed on impact.
		db.fixedRotation = false;
		b3BodyId freeBody = b3CreateBody( w, &db );
		b3CreateCapsuleShape( freeBody, &csd, &spear.capsule );
		float minImpactVy = -10.0f;
		for ( int s = 0; s < 4; ++s )
		{
			b3World_Step( w, 1.0f / 36.0f, 4 );
			float vy = b3Body_GetLinearVelocity( freeBody ).y;
			if ( vy > minImpactVy )
			{
				minImpactVy = vy;
			}
		}
		ENSURE( minImpactVy > -2.0f );
		b3DestroyWorld( w );
		b3DestroyVoxelData( beamData );
	}

	// 13. Thin r = 5 mm CookingStick TOI starting <= 1.25 mm above 1-cell floor must not tunnel.
	{
		b3Shape stick = { 0 };
		stick.type = b3_capsuleShape;
		stick.capsule = (b3Capsule){ { 0.0f, -0.05f, 0.0f }, { 0.0f, 0.05f, 0.0f }, 0.005f };
		b3Sweep sweepA = { b3Vec3_zero, b3Vec3_zero, b3Vec3_zero, b3Quat_identity, b3Quat_identity };
		const float gaps[] = { 0.0002f, 0.0005f, 0.0010f, 0.00125f, 0.0020f };
		for ( int gi = 0; gi < ARRAY_COUNT( gaps ); ++gi )
		{
			float tipCenterY = floorTop + 0.005f + gaps[gi];
			b3Sweep sweepB = { b3Vec3_zero, { 3.2f, tipCenterY + 0.05f, 3.2f },
							   { 3.2f, tipCenterY + 0.05f - 0.50f, 3.2f }, b3Quat_identity, b3Quat_identity };
			b3TOIOutput toi = b3VoxelTimeOfImpact( floorData, &stick, &sweepA, &sweepB, 1.0f );
			ENSURE( toi.fraction > 0.0f && toi.fraction < 0.05f );
			ENSURE( toi.point.y >= floorTop - 0.001f );
		}
	}

	// 14. Voxel material rollingResistance is honored (matching contact.c:770) so smooth
	//     capsules settle laterally on floors with non-zero rollingResistance.
	{
		b3WorldDef wd = b3DefaultWorldDef();
		wd.gravity = (b3Vec3){ 0.0f, -9.81f, 0.0f };
		b3WorldId w = b3CreateWorld( &wd );
		b3BodyDef sb = b3DefaultBodyDef();
		b3BodyId g = b3CreateBody( w, &sb );
		b3ShapeDef sd = b3DefaultShapeDef();
		sd.baseMaterial.friction = 0.8f;
		sd.baseMaterial.rollingResistance = 0.1f;
		b3CreateVoxelShape( g, &sd, floorData );
		b3BodyDef db = b3DefaultBodyDef();
		db.type = b3_dynamicBody;
		db.position = (b3Pos){ 1.6, floorTop + 0.0075, 3.2 };
		db.linearVelocity = (b3Vec3){ 0.8f, 0.0f, 0.0f };
		b3BodyId pencil = b3CreateBody( w, &db );
		b3ShapeDef csd = b3DefaultShapeDef();
		csd.density = 1.0f;
		csd.baseMaterial.friction = 0.8f;
		csd.baseMaterial.rollingResistance = 0.0f;
		b3Capsule cap = { { 0.0f, 0.0f, -0.05f }, { 0.0f, 0.0f, 0.05f }, 0.0075f };
		b3CreateCapsuleShape( pencil, &csd, &cap );
		for ( int s = 0; s < 120; ++s )
		{
			b3World_Step( w, 1.0f / 60.0f, 4 );
		}
		ENSURE( b3Length( b3Body_GetLinearVelocity( pencil ) ) < 0.05f );
		b3DestroyWorld( w );
	}

	b3DestroyVoxelData( floorData );
	return 0;
}

static int TestNonlinearCastAndContact( void )
{
	// 1. Mid-arc 120-degree sword-tip graze: s(0) > 0, s(0.5) < 0, s(1) > 0.
	//    Proves both b3ShapeCastNonlinearPair and b3VoxelCastNonlinear catch mid-arc hits
	//    that chordal/endpoint-separated checks miss.
	{
		// Blade tip capsule/segment from pivot (0,0,0) out to +X=0.90m, swinging from -60 deg to +60 deg around +Y.
		b3Vec3 bladePts[2] = { { 0.45f, 0.0f, 0.0f }, { 0.90f, 0.0f, 0.0f } };
		b3ShapeProxy blade = { bladePts, 2, 0.015f };
		float rad = 120.0f * ( 3.14159265f / 180.0f );
		b3NonlinearMotion bladeMotion = {
			.start = { b3Vec3_zero, b3MakeQuatFromAxisAngle( (b3Vec3){ 0.0f, 1.0f, 0.0f }, -0.5f * rad ) },
			.localCenter = b3Vec3_zero,
			.linearVelocity = b3Vec3_zero,
			.angularVelocity = { 0.0f, rad, 0.0f },
		};
		// Post sits at (0.85, 0, 0) (r=0.05 -> x=[0.80..0.90], missed at -60 deg and +60 deg where tip x=0.45!).
		b3BoxHull postHull = b3MakeBoxHull( 0.05f, 0.25f, 0.05f );
		b3ShapeProxy postProxy = { b3GetHullPoints( &postHull.base ), postHull.base.vertexCount, 0.0f };
		b3NonlinearMotion postMotion = {
			.start = { { 0.85f, 0.0f, 0.0f }, b3Quat_identity },
			.localCenter = b3Vec3_zero,
			.linearVelocity = b3Vec3_zero,
			.angularVelocity = b3Vec3_zero,
		};
		b3NonlinearCastPairInput in = {
			.proxyA = postProxy,
			.proxyB = blade,
			.motionA = postMotion,
			.motionB = bladeMotion,
			.maxFraction = 1.0f,
			.targetDistance = 0.0f,
			.stopAtPenetration = false,
		};
		b3NonlinearCastOutput pairOut = b3ShapeCastNonlinearPair( &in );
		ENSURE( pairOut.hit );
		ENSURE( pairOut.fraction > 0.30f && pairOut.fraction < 0.55f );
		ENSURE( b3Length( b3Sub( pairOut.pointA, pairOut.pointB ) ) < 0.003f );
		ENSURE_SMALL( b3Dot( pairOut.normalA, pairOut.normalB ) + 1.0f, 1.0e-4f );

		// Same 120-degree sword-tip graze against a 1-cell voxel post (x=[0.8..0.9], y=[-0.2..0.2], z=[0.0..0.1]).
		b3VoxelDef postDef = b3DefaultVoxelDef();
		postDef.cellSize = 0.1f;
		postDef.cellCountX = 16;
		postDef.cellCountY = 8;
		postDef.cellCountZ = 8;
		postDef.origin = (b3Vec3){ 0.0f, -0.4f, -0.4f };
		b3VoxelData* postVox = b3CreateVoxelData( &postDef );
		b3VoxelData_FillBox( postVox, 8, 2, 4, 9, 6, 5, true );
		b3NonlinearMotion voxMotion = {
			.start = b3Transform_identity,
			.localCenter = b3Vec3_zero,
			.linearVelocity = b3Vec3_zero,
			.angularVelocity = b3Vec3_zero,
		};
		b3NonlinearCastOutput voxOut = b3VoxelCastNonlinear( postVox, &voxMotion, &blade, &bladeMotion, 1.0f, 0.0f, false );
		ENSURE( voxOut.hit );
		ENSURE( voxOut.fraction > 0.30f && voxOut.fraction < 0.55f );
		ENSURE( voxOut.triangleIndex >= 0 );
		int hx, hy, hz, hfc;
		ENSURE( b3UnpackVoxelHit( postVox, voxOut.triangleIndex, &hx, &hy, &hz, &hfc ) );
		ENSURE( hx == 8 && hz == 4 );
		b3DestroyVoxelData( postVox );
	}

	// 2. stopAtPenetration = false: tangential slide and outward exit return miss, while diving
	//    deeper returns hit at fraction == 0.0f.
	{
		b3BoxHull floorBox = b3MakeBoxHull( 1.0f, 0.1f, 1.0f );
		b3ShapeProxy floorProxy = { b3GetHullPoints( &floorBox.base ), floorBox.base.vertexCount, 0.0f };
		b3Vec3 pt = b3Vec3_zero;
		b3ShapeProxy ball = { &pt, 1, 0.05f };
		b3NonlinearMotion staticA = { .start = b3Transform_identity };

		// Overlapping top face at y = 0.10 (ball center at y = 0.13, pen = 0.02m).
		b3NonlinearMotion slideB = { .start = { { 0.0f, 0.13f, 0.0f }, b3Quat_identity }, .linearVelocity = { 2.0f, 0.0f, 0.0f } };
		b3NonlinearCastPairInput in = { floorProxy, ball, staticA, slideB, 1.0f, 0.0f, false };
		ENSURE( !b3ShapeCastNonlinearPair( &in ).hit );

		// Moving upward out of the floor: must also miss.
		in.motionB.linearVelocity = (b3Vec3){ 0.0f, 1.0f, 0.0f };
		ENSURE( !b3ShapeCastNonlinearPair( &in ).hit );

		// Diving deeper downward into the floor: must hit at t = 0.
		in.motionB.linearVelocity = (b3Vec3){ 0.0f, -1.0f, 0.0f };
		b3NonlinearCastOutput dive = b3ShapeCastNonlinearPair( &in );
		ENSURE( dive.hit && dive.fraction == 0.0f );
		ENSURE( dive.normalA.y > 0.99f );

		// Same check on a multi-brick flat voxel floor (no phantom seam hits when sliding across bricks).
		b3VoxelDef fd = b3DefaultVoxelDef();
		fd.cellSize = 0.1f;
		fd.cellCountX = 32;
		fd.cellCountY = 8;
		fd.cellCountZ = 16;
		b3VoxelData* flat = b3CreateVoxelData( &fd );
		b3VoxelData_FillBox( flat, 0, 0, 0, 32, 2, 16, true );
		b3NonlinearMotion vSlide = { .start = { { 0.2f, 0.23f, 0.8f }, b3Quat_identity }, .linearVelocity = { 2.5f, 0.0f, 0.0f } };
		ENSURE( !b3VoxelCastNonlinear( flat, &staticA, &ball, &vSlide, 1.0f, 0.0f, false ).hit );
		vSlide.linearVelocity = (b3Vec3){ 0.0f, -1.0f, 0.0f };
		b3NonlinearCastOutput vDive = b3VoxelCastNonlinear( flat, &staticA, &ball, &vSlide, 1.0f, 0.0f, false );
		ENSURE( vDive.hit && vDive.fraction == 0.0f && vDive.normalA.y > 0.99f );
		// stopAtPenetration = true catches the resting overlap at t = 0 even while sliding tangentially.
		vSlide.linearVelocity = (b3Vec3){ 2.5f, 0.0f, 0.0f };
		b3NonlinearCastOutput vStop = b3VoxelCastNonlinear( flat, &staticA, &ball, &vSlide, 1.0f, 0.0f, true );
		ENSURE( vStop.hit && vStop.fraction == 0.0f );
		b3DestroyVoxelData( flat );
	}

	// 3. Bilateral rotating pair: both A and B translate and spin toward each other.
	{
		b3Vec3 seg[2] = { { -0.4f, 0.0f, 0.0f }, { 0.4f, 0.0f, 0.0f } };
		b3ShapeProxy bar = { seg, 2, 0.02f };
		b3NonlinearMotion mA = {
			.start = { { -0.6f, 0.0f, 0.0f }, b3Quat_identity },
			.linearVelocity = { 0.8f, 0.0f, 0.0f },
			.angularVelocity = { 0.0f, 1.2f, 0.0f },
		};
		b3NonlinearMotion mB = {
			.start = { { 0.6f, 0.0f, 0.0f }, b3Quat_identity },
			.linearVelocity = { -0.8f, 0.0f, 0.0f },
			.angularVelocity = { 0.0f, -1.2f, 0.0f },
		};
		b3NonlinearCastPairInput in = { bar, bar, mA, mB, 1.0f, 0.0f, true };
		b3NonlinearCastOutput out = b3ShapeCastNonlinearPair( &in );
		ENSURE( out.hit && out.fraction > 0.0f && out.fraction < 1.0f );
		ENSURE( b3Length( b3Sub( out.pointA, out.pointB ) ) < 0.003f );
		ENSURE_SMALL( b3Dot( out.normalA, out.normalB ) + 1.0f, 1.0e-4f );
	}

	// 4. b3VoxelCastNonlinear catches a fast rotating blade striking a 1-cell thin roof mid-arc
	//    and a carved dent brick.
	{
		b3VoxelDef rd = b3DefaultVoxelDef();
		rd.cellSize = 0.1f;
		rd.cellCountX = 24;
		rd.cellCountY = 16;
		rd.cellCountZ = 24;
		b3VoxelData* roof = b3CreateVoxelData( &rd );
		b3VoxelData_FillBox( roof, 0, 10, 0, 24, 11, 24, true ); // 1-cell thin roof y=[1.0..1.1]
		b3VoxelEdit dent = { 12, 10, 12, 0, 0 };
		b3VoxelData_SetCells( roof, &dent, 1 );

		b3Vec3 bladePts[2] = { { 0.0f, 0.25f, 0.0f }, { 0.0f, 0.85f, 0.0f } };
		b3ShapeProxy blade = { bladePts, 2, 0.015f };
		float rad = 120.0f * ( 3.14159265f / 180.0f );
		b3NonlinearMotion staticA = { .start = b3Transform_identity };
		// Blade sweeps overhead at x = 0.5 (solid roof) from -60 deg to +60 deg around Z, piercing y=1.0 mid-arc.
		b3NonlinearMotion swing = {
			.start = { { 0.5f, 0.20f, 0.5f }, b3MakeQuatFromAxisAngle( (b3Vec3){ 0.0f, 0.0f, 1.0f }, -0.5f * rad ) },
			.angularVelocity = { 0.0f, 0.0f, rad },
		};
		b3NonlinearCastOutput hit = b3VoxelCastNonlinear( roof, &staticA, &blade, &swing, 1.0f, 0.0f, false );
		ENSURE( hit.hit && hit.fraction > 0.0f && hit.fraction < 0.6f );
		ENSURE( hit.normalA.y < -0.9f );

		// Same swing aligned straight into the carved dent hole (x=1.25, z=1.25) clears cleanly!
		swing.start.p = (b3Vec3){ 1.25f, 0.20f, 1.25f };
		b3Vec3 tipOnly = { 0.0f, 0.85f, 0.0f };
		b3ShapeProxy tip = { &tipOnly, 1, 0.015f };
		swing.angularVelocity = b3Vec3_zero;
		swing.linearVelocity = (b3Vec3){ 0.0f, 0.20f, 0.0f };
		swing.start.q = b3Quat_identity;
		ENSURE( !b3VoxelCastNonlinear( roof, &staticA, &tip, &swing, 1.0f, 0.0f, false ).hit );
		b3DestroyVoxelData( roof );
	}

	// 5. EPA-free b3ShapeContact: separated, rounded border, deep penetration, zero-thickness plate,
	//    and voxel-vs-convex sign convention parity.
	{
		b3ContactGeom boxA = { .type = b3_contactGeomBox, .boxHalf = { 0.2f, 0.2f, 0.2f }, .boxRadius = 0.0f };
		b3ContactGeom boxB = { .type = b3_contactGeomBox, .boxHalf = { 0.2f, 0.2f, 0.2f }, .boxRadius = 0.0f };
		// Separated by 0.02m.
		b3ShapeContactOutput sep = b3ShapeContact(
			&boxA, (b3Transform){ b3Vec3_zero, b3Quat_identity },
			&boxB, (b3Transform){ { 0.42f, 0.0f, 0.0f }, b3Quat_identity }, 0.05f );
		ENSURE( sep.hit && b3AbsFloat( sep.distance - 0.02f ) < 1.0e-3f && sep.normalA.x > 0.99f );
		ENSURE( !b3ShapeContact( &boxA, (b3Transform){ b3Vec3_zero, b3Quat_identity },
								 &boxB, (b3Transform){ { 0.42f, 0.0f, 0.0f }, b3Quat_identity }, 0.01f ).hit );

		// Deep box-vs-box penetration (overlap 0.06m along +X).
		b3ShapeContactOutput deep = b3ShapeContact(
			&boxA, (b3Transform){ b3Vec3_zero, b3Quat_identity },
			&boxB, (b3Transform){ { 0.34f, 0.0f, 0.0f }, b3Quat_identity }, 0.0f );
		ENSURE( deep.hit && b3AbsFloat( deep.distance - ( -0.06f ) ) < 1.0e-3f && deep.normalA.x > 0.99f );
		ENSURE_SMALL( b3Dot( b3Sub( deep.pointB, deep.pointA ), deep.normalA ) - deep.distance, 1.0e-3f );

		// Rounded cuboid border overlap (d_core > 0, dist < 0).
		b3ContactGeom roundA = { .type = b3_contactGeomBox, .boxHalf = { 0.18f, 0.18f, 0.18f }, .boxRadius = 0.02f };
		b3ContactGeom sphB = { .type = b3_contactGeomSphere, .sphere = { b3Vec3_zero, 0.05f } };
		b3ShapeContactOutput rOut = b3ShapeContact(
			&roundA, (b3Transform){ b3Vec3_zero, b3Quat_identity },
			&sphB, (b3Transform){ { 0.24f, 0.0f, 0.0f }, b3Quat_identity }, 0.0f );
		ENSURE( rOut.hit && b3AbsFloat( rOut.distance - ( -0.01f ) ) < 1.0e-3f && rOut.normalA.x > 0.99f );

		// Zero-thickness plate (boxHalf.y == 0): must never assert or NaN.
		b3ContactGeom plate = { .type = b3_contactGeomBox, .boxHalf = { 0.5f, 0.0f, 0.5f }, .boxRadius = 0.0f };
		b3ShapeContactOutput pOut = b3ShapeContact(
			&plate, (b3Transform){ b3Vec3_zero, b3Quat_identity },
			&sphB, (b3Transform){ { 0.0f, 0.03f, 0.0f }, b3Quat_identity }, 0.0f );
		ENSURE( pOut.hit && pOut.distance < -0.018f && pOut.normalA.y > 0.99f );
		b3ShapeContactOutput pBox = b3ShapeContact(
			&plate, (b3Transform){ b3Vec3_zero, b3Quat_identity },
			&boxB, (b3Transform){ { 0.0f, 0.18f, 0.0f }, b3Quat_identity }, 0.0f );
		ENSURE( pBox.hit && pBox.distance < -0.018f && pBox.normalA.y > 0.99f );

		// Voxel-vs-capsule deep contact sign parity (normalA points voxel -> capsule, and flipped).
		b3VoxelDef fd = b3DefaultVoxelDef();
		fd.cellSize = 0.1f;
		fd.cellCountX = 32;
		fd.cellCountY = 16;
		fd.cellCountZ = 32;
		b3VoxelData* floorData = b3CreateVoxelData( &fd );
		b3VoxelData_FillBox( floorData, 0, 7, 0, 32, 8, 32, true );
		const float floorTop = 0.8f;
		b3ContactGeom voxG = { .type = b3_contactGeomVoxel, .voxel = floorData };
		b3ContactGeom capG = { .type = b3_contactGeomCapsule, .capsule = { { -0.2f, 0.0f, 0.0f }, { 0.2f, 0.0f, 0.0f }, 0.02f } };
		b3Transform capXf = { { 1.6f, floorTop - 0.01f, 1.6f }, b3Quat_identity };
		b3ShapeContactOutput vc = b3ShapeContact( &voxG, b3Transform_identity, &capG, capXf, 0.0f );
		ENSURE( vc.hit && vc.normalA.y > 0.99f && vc.distance < -0.028f );
		b3ShapeContactOutput cv = b3ShapeContact( &capG, capXf, &voxG, b3Transform_identity, 0.0f );
		ENSURE( cv.hit && cv.normalA.y < -0.99f && b3AbsFloat( cv.distance - vc.distance ) < 1.0e-4f );
		ENSURE_SMALL( b3Dot( b3Sub( vc.pointB, vc.pointA ), vc.normalA ) - vc.distance, 1.0e-3f );
		ENSURE_SMALL( b3Dot( b3Sub( cv.pointB, cv.pointA ), cv.normalA ) - cv.distance, 1.0e-3f );

		// [WARN-1] RoundedBox penetrating 5 mm and sphere 6 cm above floor with maxDistance = 0.15.
		b3ContactGeom rBox = { .type = b3_contactGeomBox, .boxHalf = { 0.10f, 0.10f, 0.10f }, .boxRadius = 0.05f };
		b3Transform rbXf = { { 1.6f, floorTop + 0.145f, 1.6f }, b3Quat_identity };
		b3ShapeContactOutput rbc = b3ShapeContact( &voxG, b3Transform_identity, &rBox, rbXf, 0.05f );
		ENSURE( rbc.hit && b3AbsFloat( rbc.distance - ( -0.005f ) ) < 1.0e-3f && rbc.normalA.y > 0.99f );
		ENSURE_SMALL( b3Dot( b3Sub( rbc.pointB, rbc.pointA ), rbc.normalA ) - rbc.distance, 1.0e-3f );

		b3ContactGeom sHigh = { .type = b3_contactGeomSphere, .sphere = { b3Vec3_zero, 0.05f } };
		b3Transform shXf = { { 1.6f, floorTop + 0.11f, 1.6f }, b3Quat_identity };
		b3ShapeContactOutput shc = b3ShapeContact( &voxG, b3Transform_identity, &sHigh, shXf, 0.15f );
		ENSURE( shc.hit && b3AbsFloat( shc.distance - 0.06f ) < 1.0e-3f && shc.normalA.y > 0.99f );
		ENSURE_SMALL( b3Dot( b3Sub( shc.pointB, shc.pointA ), shc.normalA ) - shc.distance, 1.0e-3f );

		b3ShapeContactOutput infc = b3ShapeContact( &voxG, b3Transform_identity, &rBox, rbXf, FLT_MAX );
		ENSURE( infc.hit && b3AbsFloat( infc.distance - ( -0.005f ) ) < 1.0e-3f && infc.normalA.y > 0.99f );

		b3DestroyVoxelData( floorData );
	}

	// 6. [BLOCKER-1] b3OverlapVoxelAt uses inverted rel0 (A -> B): solid containment hits, offset air misses.
	{
		b3VoxelDef d = b3DefaultVoxelDef();
		d.cellSize = 0.1f;
		d.cellCountX = 16;
		d.cellCountY = 16;
		d.cellCountZ = 16;
		b3VoxelData* solid = b3CreateVoxelData( &d );
		b3VoxelData_FillBox( solid, 0, 0, 0, 16, 16, 16, true );
		b3Vec3 bp = b3Vec3_zero;
		b3ShapeProxy ball = { &bp, 1, 0.05f };
		b3NonlinearMotion staticA = { .start = b3Transform_identity };
		b3NonlinearMotion insideB = { .start = { { 0.8f, 0.8f, 0.8f }, b3Quat_identity } };
		b3NonlinearCastOutput hitIn = b3VoxelCastNonlinear( solid, &staticA, &ball, &insideB, 1.0f, 0.0f, true );
		ENSURE( hitIn.hit && hitIn.fraction == 0.0f );
		// maxFraction == 0.0f must also report t = 0 overlap consistently.
		b3NonlinearCastOutput hitZero = b3VoxelCastNonlinear( solid, &staticA, &ball, &insideB, 0.0f, 0.0f, true );
		ENSURE( hitZero.hit && hitZero.fraction == 0.0f );
		b3DestroyVoxelData( solid );

		// Offset origin (-1.6,-1.6,-1.6) with solid cells [20..28]^3 -> world [+0.4..+1.2]^3.
		b3VoxelDef od = b3DefaultVoxelDef();
		od.cellSize = 0.1f;
		od.cellCountX = 32;
		od.cellCountY = 32;
		od.cellCountZ = 32;
		od.origin = (b3Vec3){ -1.6f, -1.6f, -1.6f };
		b3VoxelData* off = b3CreateVoxelData( &od );
		b3VoxelData_FillBox( off, 20, 20, 20, 28, 28, 28, true ); // world [+0.4..+1.2]^3
		b3NonlinearMotion airB = { .start = { { -0.8f, -0.8f, -0.8f }, b3Quat_identity } };
		ENSURE( !b3VoxelCastNonlinear( off, &staticA, &ball, &airB, 1.0f, 0.0f, true ).hit );
		// Moved grid A with non-zero start.p must hit when B sits on world solid, miss on mirrored air.
		b3NonlinearMotion movedA = { .start = { { 10.0f, 0.0f, 0.0f }, b3Quat_identity } };
		b3NonlinearMotion hitMoved = { .start = { { 10.8f, 0.8f, 0.8f }, b3Quat_identity } };
		b3NonlinearMotion missMoved = { .start = { { 9.2f, -0.8f, -0.8f }, b3Quat_identity } };
		ENSURE( b3VoxelCastNonlinear( off, &movedA, &ball, &hitMoved, 1.0f, 0.0f, true ).hit );
		ENSURE( !b3VoxelCastNonlinear( off, &movedA, &ball, &missMoved, 1.0f, 0.0f, true ).hit );
		b3DestroyVoxelData( off );
	}

	// 7. [BLOCKER-2] Near-hilt 120-deg 1.82m spear swings converge cleanly within maxIter=256 (0 misses).
	{
		b3Vec3 spearPts[2] = { { 0.0f, 0.0f, 0.0f }, { 1.82f, 0.0f, 0.0f } };
		b3ShapeProxy spear = { spearPts, 2, 0.02f };
		b3BoxHull postHull = b3MakeBoxHull( 0.05f, 0.30f, 0.05f );
		b3ShapeProxy postProxy = { b3GetHullPoints( &postHull.base ), postHull.base.vertexCount, 0.0f };
		float rad = 120.0f * ( 3.14159265f / 180.0f );
		b3NonlinearMotion postM = { .start = { { 0.15f, 0.0f, 0.05f }, b3Quat_identity } };
		b3NonlinearMotion spearM = {
			.start = { b3Vec3_zero, b3MakeQuatFromAxisAngle( (b3Vec3){ 0.0f, 1.0f, 0.0f }, -0.5f * rad ) },
			.angularVelocity = { 0.0f, rad, 0.0f },
		};
		b3NonlinearCastPairInput in = { postProxy, spear, postM, spearM, 1.0f, 0.0f, false };
		b3NonlinearCastOutput hit = b3ShapeCastNonlinearPair( &in );
		ENSURE( hit.hit );
		ENSURE( hit.fraction > 0.0f && hit.fraction < 0.25f );

		// Randomized near-hilt sweep (200 poses hitting posts along r in [0.12..0.45]): 0 misses.
		uint32_t rng = 0xB0C2026u;
		for ( int i = 0; i < 200; ++i )
		{
			rng = rng * 1664525u + 1013904223u;
			float r = 0.12f + ( (float)( rng & 0xFFFFu ) / 65535.0f ) * 0.33f;
			rng = rng * 1664525u + 1013904223u;
			float ang = -0.35f * rad + ( (float)( rng & 0xFFFFu ) / 65535.0f ) * 0.70f * rad;
			b3NonlinearCastPairInput ri = {
				.proxyA = postProxy,
				.proxyB = spear,
				.motionA = { .start = { { r * cosf( ang ), 0.0f, -r * sinf( ang ) }, b3Quat_identity } },
				.motionB = spearM,
				.maxFraction = 1.0f,
				.targetDistance = 0.0f,
				.stopAtPenetration = false,
			};
			b3NonlinearCastOutput ro = b3ShapeCastNonlinearPair( &ri );
			ENSURE( ro.hit );
		}
	}

	// 8. [BLOCKER-3] One-sided voxel face backside rejection (all 3 repros).
	{
		b3VoxelDef fd = b3DefaultVoxelDef();
		fd.cellSize = 0.1f;
		fd.cellCountX = 16;
		fd.cellCountY = 16;
		fd.cellCountZ = 16;
		b3VoxelData* floor = b3CreateVoxelData( &fd );
		b3VoxelData_FillBox( floor, 0, 0, 0, 16, 2, 16, true ); // y=[0.0..0.2]
		b3NonlinearMotion staticA = { .start = b3Transform_identity };
		b3Vec3 bp = b3Vec3_zero;
		b3ShapeProxy ball05 = { &bp, 1, 0.05f };
		b3NonlinearMotion esc = { .start = { { 0.8f, 0.18f, 0.8f }, b3Quat_identity }, .linearVelocity = { 0.0f, 1.0f, 0.0f } };
		ENSURE( !b3VoxelCastNonlinear( floor, &staticA, &ball05, &esc, 1.0f, 0.0f, false ).hit );
		b3NonlinearMotion dive = esc;
		dive.linearVelocity = (b3Vec3){ 0.0f, -1.0f, 0.0f };
		b3NonlinearCastOutput dHit = b3VoxelCastNonlinear( floor, &staticA, &ball05, &dive, 1.0f, 0.0f, false );
		ENSURE( dHit.hit && dHit.fraction == 0.0f && dHit.normalA.y > 0.99f );
		b3DestroyVoxelData( floor );

		b3VoxelData* roof = b3CreateVoxelData( &fd );
		b3VoxelData_FillBox( roof, 0, 10, 0, 16, 11, 16, true ); // y=[1.0..1.1]
		b3ShapeProxy ball02 = { &bp, 1, 0.02f };
		b3NonlinearMotion rEsc = { .start = { { 0.8f, 1.07f, 0.8f }, b3Quat_identity }, .linearVelocity = { 0.0f, 1.0f, 0.0f } };
		ENSURE( !b3VoxelCastNonlinear( roof, &staticA, &ball02, &rEsc, 1.0f, 0.0f, false ).hit );
		b3DestroyVoxelData( roof );
	}

	// 9. [BLOCKER-4] Exact Coriolis and Symmetric Coriolis bow bounds.
	{
		b3VoxelDef cd = b3DefaultVoxelDef();
		cd.cellSize = 0.1f;
		cd.cellCountX = 8;
		cd.cellCountY = 8;
		cd.cellCountZ = 8;
		cd.origin = (b3Vec3){ -0.4f, -0.4f, -0.4f };
		b3VoxelData* cube = b3CreateVoxelData( &cd );
		b3VoxelData_FillBox( cube, 3, 3, 3, 5, 5, 5, true ); // [-0.1..+0.1]^3
		b3Vec3 bp = b3Vec3_zero;
		b3ShapeProxy ball = { &bp, 1, 0.02f };

		// Exact Coriolis: spinning voxel body A around Y while ball B translates past pivot with mid-arc hit.
		b3NonlinearMotion rotA = {
			.start = b3Transform_identity,
			.angularVelocity = { 0.0f, 3.0f, 0.0f },
		};
		b3NonlinearMotion linB = {
			.start = { { -1.2f, 0.0f, 0.0f }, b3Quat_identity },
			.linearVelocity = { 2.4f, 0.0f, 0.0f },
		};
		b3NonlinearCastOutput c1 = b3VoxelCastNonlinear( cube, &rotA, &ball, &linB, 1.0f, 0.0f, false );
		ENSURE( c1.hit && c1.fraction > 0.3f && c1.fraction < 0.6f );

		// Symmetric Coriolis: both A (voxel body) and B (offset arm) counter-rotate with translational pass.
		b3Vec3 armPt = { 0.0f, 0.0f, 0.6f };
		b3ShapeProxy arm = { &armPt, 1, 0.05f };
		b3NonlinearMotion rotA2 = {
			.start = b3Transform_identity,
			.angularVelocity = { 0.0f, 2.0f, 0.0f },
		};
		b3NonlinearMotion rotB2 = {
			.start = { { -1.0f, 0.0f, 0.0f }, b3Quat_identity },
			.localCenter = b3Vec3_zero,
			.linearVelocity = { 2.0f, 0.0f, 0.0f },
			.angularVelocity = { 0.0f, -2.0f, 0.0f },
		};
		b3VoxelData_FillBox( cube, 0, 3, 3, 8, 5, 5, true ); // bar [-0.4..+0.4]x[-0.1..0.1]x[-0.1..0.1]
		b3NonlinearCastOutput c2 = b3VoxelCastNonlinear( cube, &rotA2, &arm, &rotB2, 1.0f, 0.0f, false );
		ENSURE( c2.hit );
		b3DestroyVoxelData( cube );
	}

	// 10. [WARN-2] Wide-wall core-overlap tangential slide vs dive with !stopAtPenetration.
	//     [WARN-3] NaN inputs return hit=0 cleanly; maxFraction==0 catches t=0 overlap.
	//     [WARN-5] stopAtPenetration==true t=0 normal incorporates angular velocity.
	{
		b3BoxHull wideWall = b3MakeBoxHull( 5.0f, 0.1f, 5.0f );
		b3ShapeProxy wallProxy = { b3GetHullPoints( &wideWall.base ), wideWall.base.vertexCount, 0.0f };
		b3Vec3 bp = b3Vec3_zero;
		b3ShapeProxy ball = { &bp, 1, 0.05f };
		b3NonlinearMotion staticA = { .start = b3Transform_identity };
		// Embedded 4m away from wall center: meanB - meanA would be strongly +X (breaking slide!).
		b3NonlinearMotion slide = { .start = { { 4.0f, 0.08f, 0.0f }, b3Quat_identity }, .linearVelocity = { 2.0f, 0.0f, 0.0f } };
		b3NonlinearCastPairInput in = { wallProxy, ball, staticA, slide, 1.0f, 0.0f, false };
		ENSURE( !b3ShapeCastNonlinearPair( &in ).hit );
		in.motionB.linearVelocity = (b3Vec3){ 0.0f, -1.0f, 0.0f };
		b3NonlinearCastOutput dive = b3ShapeCastNonlinearPair( &in );
		ENSURE( dive.hit && dive.fraction == 0.0f && dive.normalA.y > 0.99f );

		// maxFraction == 0.0f with overlapping shapes hits consistently.
		in.maxFraction = 0.0f;
		in.stopAtPenetration = true;
		ENSURE( b3ShapeCastNonlinearPair( &in ).hit );

		// NaN guards must never trap or assert.
		float nan = 0.0f / 0.0f;
		in.maxFraction = nan;
		ENSURE( !b3ShapeCastNonlinearPair( &in ).hit );
		in.maxFraction = 1.0f;
		in.motionB.linearVelocity.x = nan;
		ENSURE( !b3ShapeCastNonlinearPair( &in ).hit );
		b3Transform idXf = b3GetNonlinearTransform( &in.motionB, 0.5f );
		ENSURE( idXf.p.x == 0.0f && idXf.q.s == 1.0f );
		b3ContactGeom sph = { .type = b3_contactGeomSphere, .sphere = { b3Vec3_zero, 0.05f } };
		ENSURE( !b3ShapeContact( &sph, b3Transform_identity, &sph, b3Transform_identity, nan ).hit );

		// [WARN-5] Rotating voxel stopAtPenetration t=0 normal uses omega x (worldPt - c0).
		b3VoxelDef d = b3DefaultVoxelDef();
		d.cellSize = 0.1f;
		d.cellCountX = 8;
		d.cellCountY = 8;
		d.cellCountZ = 8;
		b3VoxelData* blk = b3CreateVoxelData( &d );
		b3VoxelData_FillBox( blk, 0, 0, 0, 8, 8, 8, true );
		b3NonlinearMotion spinA = { .start = b3Transform_identity, .angularVelocity = { 0.0f, 0.0f, 4.0f } };
		b3NonlinearMotion stillB = { .start = { { 0.5f, 0.1f, 0.4f }, b3Quat_identity } };
		b3NonlinearCastOutput sp = b3VoxelCastNonlinear( blk, &spinA, &ball, &stillB, 1.0f, 0.0f, true );
		ENSURE( sp.hit && sp.fraction == 0.0f && sp.normalA.y > 0.9f );
		b3DestroyVoxelData( blk );
	}

	// 11. Sharp (radius == 0) b3BoxHull dropped onto a solid voxel floor (linear + 500 random linear/rotating drops).
	{
		b3VoxelDef d = b3DefaultVoxelDef();
		d.cellSize = 0.1f;
		d.cellCountX = 32;
		d.cellCountY = 8;
		d.cellCountZ = 32;
		b3VoxelData* floorData = b3CreateVoxelData( &d );
		b3VoxelData_FillBox( floorData, 0, 0, 0, 32, 4, 32, true );
		const float floorTop = 0.4f;

		b3BoxHull boxHull = b3MakeBoxHull( 0.08f, 0.08f, 0.08f );
		b3ShapeProxy boxProxy = { b3GetHullPoints( &boxHull.base ), boxHull.base.vertexCount, 0.0f };
		b3NonlinearMotion staticA = { .start = b3Transform_identity };

		// Direct linear drop (lands at distance == 0 on iter == 1 with !resolvedNormal).
		b3NonlinearMotion drop = {
			.start = { { 1.6f, floorTop + 0.35f, 1.6f }, b3Quat_identity },
			.linearVelocity = { 0.0f, -1.0f, 0.0f },
		};
		b3NonlinearCastOutput linHit = b3VoxelCastNonlinear( floorData, &staticA, &boxProxy, &drop, 1.0f, 0.0f, true );
		ENSURE( linHit.hit && b3AbsFloat( linHit.fraction - 0.27f ) < 2.0e-3f && linHit.normalA.y > 0.99f );

		// 500 random linear/rotating drops onto the floor: must achieve 500/500 hits.
		uint32_t rng = 0x51A9BEEFu;
		int hits = 0;
		for ( int i = 0; i < 500; ++i )
		{
			rng = rng * 1664525u + 1013904223u;
			float rx = 0.6f + 2.0f * ( (float)( rng & 0xFFFFu ) / 65535.0f );
			rng = rng * 1664525u + 1013904223u;
			float rz = 0.6f + 2.0f * ( (float)( rng & 0xFFFFu ) / 65535.0f );
			rng = rng * 1664525u + 1013904223u;
			float ry = floorTop + 0.25f + 0.5f * ( (float)( rng & 0xFFFFu ) / 65535.0f );
			rng = rng * 1664525u + 1013904223u;
			float ax = ( (float)( rng & 0xFFFFu ) / 65535.0f - 0.5f ) * 2.0f;
			rng = rng * 1664525u + 1013904223u;
			float ay = ( (float)( rng & 0xFFFFu ) / 65535.0f - 0.5f ) * 2.0f;
			rng = rng * 1664525u + 1013904223u;
			float az = ( (float)( rng & 0xFFFFu ) / 65535.0f - 0.5f ) * 2.0f;
			rng = rng * 1664525u + 1013904223u;
			float angle = 3.14159f * ( (float)( rng & 0xFFFFu ) / 65535.0f );
			b3Vec3 axis = { ax, ay, az };
			if ( b3LengthSquared( axis ) < 1.0e-6f )
			{
				axis = (b3Vec3){ 0.0f, 1.0f, 0.0f };
			}
			b3Quat q = b3MakeQuatFromAxisAngle( b3Normalize( axis ), angle );
			b3Vec3 omega = b3Vec3_zero;
			if ( ( i & 1 ) != 0 )
			{
				rng = rng * 1664525u + 1013904223u;
				float wx = ( (float)( rng & 0xFFFFu ) / 65535.0f - 0.5f ) * 6.0f;
				rng = rng * 1664525u + 1013904223u;
				float wz = ( (float)( rng & 0xFFFFu ) / 65535.0f - 0.5f ) * 6.0f;
				omega = (b3Vec3){ wx, 0.0f, wz };
			}
			b3NonlinearMotion m = {
				.start = { { rx, ry, rz }, q },
				.linearVelocity = { 0.0f, -1.2f, 0.0f },
				.angularVelocity = omega,
			};
			b3NonlinearCastOutput h = b3VoxelCastNonlinear( floorData, &staticA, &boxProxy, &m, 1.0f, 0.0f, true );
			if ( h.hit && h.normalA.y > 0.99f )
			{
				++hits;
			}
		}
		ENSURE( hits == 500 );
		b3DestroyVoxelData( floorData );
	}

	return 0;
}

int VoxelTest( void )
{
	RUN_SUBTEST( TestBrickPoolAndHalo );
	RUN_SUBTEST( TestSeamSliding );
	RUN_SUBTEST( TestRestingPileSleep );
	RUN_SUBTEST( TestManifoldCapAndInterior );
	RUN_SUBTEST( TestSetCellsSelectiveWakeAndCOW );
	RUN_SUBTEST( TestMoverPreSolveAndDynamic );
	RUN_SUBTEST( TestDeterminism );
	RUN_SUBTEST( TestAuditRegressions );
	RUN_SUBTEST( TestM4Regressions );
	RUN_SUBTEST( TestM4AuditFixes );
	RUN_SUBTEST( TestSurfaceTightAabbAndCrossSlabSeam );
	RUN_SUBTEST( TestFillBoxesSetCellsSkipAndBuriedQuery );
	RUN_SUBTEST( TestBoxVsVoxelMatchesGeneralHull );
	RUN_SUBTEST( TestThinVoxelSlabToiStopsOnThinRoof );
	RUN_SUBTEST( TestCapsuleVsVoxelAnalytical );
	RUN_SUBTEST( TestNonlinearCastAndContact );
	return 0;
}
