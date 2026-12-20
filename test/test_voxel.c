// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "box3d/box3d.h"
#include "box3d/collision.h"
#include "box3d/constants.h"
#include "box3d/math_functions.h"
#include "physics_world.h"
#include "recording.h"
#include "test_macros.h"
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

int VoxelTest( void )
{
	RUN_SUBTEST( TestBrickPoolAndHalo );
	RUN_SUBTEST( TestSeamSliding );
	RUN_SUBTEST( TestRestingPileSleep );
	RUN_SUBTEST( TestManifoldCapAndInterior );
	RUN_SUBTEST( TestSetCellsSelectiveWakeAndCOW );
	RUN_SUBTEST( TestMoverPreSolveAndDynamic );
	RUN_SUBTEST( TestDeterminism );
	return 0;
}
