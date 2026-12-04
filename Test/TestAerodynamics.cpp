#include "Test.h"
#include "Collision/Box2.h"
#include "Collision/Capsule2.h"
#include "Collision/Convex2.h"
#include "Collision/Sphere2.h"
#include "Dynamics/RigidBody2D.h"
#include "Fluid/AerodynamicsSimulation2D.h"

#include <cmath>
#include <limits>
#include <memory>
#include <vector>

using namespace Riemann2D;

R2_TEST("Aerodynamics MAC projection removes divergence on odd and rectangular grids")
{
    for (int width : {31, 64, 120})
    {
        AerodynamicsSimulation2D air;
        R2_REQUIRE(air.Initialize({-5.0f, -2.0f}, {5.0f, 2.0f}, width, 37));
        for (int y = 0; y < air.GetHeight(); ++y)
        {
            for (int x = 0; x < air.GetWidth(); ++x)
            {
                const Vector2 p = air.GetCellCenter(x, y);
                air.AddVelocity(p, {std::sin(1.7f * p.X) + 0.3f * std::cos(2.0f * p.Y),
                                    std::cos(1.3f * p.Y) - 0.4f * std::sin(p.X)});
            }
        }
        const float before = air.ComputeMeanAbsoluteDivergence();
        air.ProjectVelocity();
        const float after = air.ComputeMeanAbsoluteDivergence();
        R2_REQUIRE(after < before * 0.05f);
        R2_REQUIRE(std::abs(air.SampleVelocity({-5.0f, 0.0f}).X) < 1.0e-6f);
        R2_REQUIRE(std::abs(air.SampleVelocity({5.0f, 0.0f}).X) < 1.0e-6f);
        R2_REQUIRE(std::abs(air.SampleVelocity({0.0f, -2.0f}).Y) < 1.0e-6f);
        R2_REQUIRE(std::abs(air.SampleVelocity({0.0f, 2.0f}).Y) < 1.0e-6f);
    }
}

R2_TEST("Aerodynamics emitter integrates density consistently across time steps and grids")
{
    float previousMass = 0.0f;
    for (int size : {48, 96})
    {
        AerodynamicsSimulation2D air;
        air.Initialize({-3.0f, -3.0f}, {3.0f, 3.0f}, size, size);
        for (int step = 0; step < size; ++step)
        {
            air.AddEmitter({0.0f, 0.0f}, 0.8f, 3.0f, {2.0f, 0.0f}, 1.0f / size);
        }
        float mass = 0.0f;
        for (float density : air.GetDensityField())
        {
            mass += density * 36.0f / (size * size);
        }
        if (previousMass > 0.0f)
        {
            R2_REQUIRE(std::abs(mass - previousMass) < 0.01f);
        }
        previousMass = mass;
    }
}

namespace TestAerodynamicCouplingCases
{
using namespace Riemann2D;

R2_TEST("Pressure field uniform pressure cancels on all supported closed shapes")
{
    const std::vector<std::shared_ptr<const Shape2>> shapes{
        std::make_shared<Sphere2>(0.7f), std::make_shared<Box2>(Vector2{1, 2}),
        std::make_shared<Capsule2>(1.0f, 0.4f),
        std::make_shared<Convex2>(std::vector<Vector2>{{-1,-1},{2,-1},{0,2}})};
    const AerodynamicSurfaceSampler2D sample = [](const Vector2&) { return AerodynamicSurfaceSample2D{12, 0, {}}; };
    for (const std::shared_ptr<const Riemann2D::Shape2>& shape : shapes)
    {
        RigidBodyDesc2D desc;
        desc.Shape = shape; desc.Transform = {{3, -2}, 0.65f};
        RigidBody2D body(desc);
        AerodynamicForceResult2D result;
        R2_REQUIRE(AerodynamicsSimulation2D::EvaluateSurfaceForce(body, sample, {}, result));
        R2_REQUIRE(result.Force.Length() < 0.0001f);
        R2_REQUIRE(std::abs(result.Torque) < 0.0001f);
    }
}

R2_TEST("Pressure field nonuniform surface pressure produces torque")
{
    RigidBodyDesc2D desc; desc.Shape = std::make_shared<Box2>(Vector2{2, 1});
    RigidBody2D body(desc);
    AerodynamicForceSettings2D settings; settings.SurfaceSamples = 192;
    AerodynamicForceResult2D result;
    R2_REQUIRE(AerodynamicsSimulation2D::EvaluateSurfaceForce(body,
        [](const Vector2& p) { return AerodynamicSurfaceSample2D{p.X * p.Y, 0, {}}; }, settings, result));
    R2_REQUIRE(result.Force.Length() < 0.0001f);
    R2_REQUIRE(std::abs(result.Torque + 8.0f) < 0.01f);
}

R2_TEST("Pressure field incident flow pushes bodies and accounts for relative motion")
{
    RigidBodyDesc2D desc; desc.Shape = std::make_shared<Sphere2>(0.5f);
    RigidBody2D body(desc);
    AerodynamicForceSettings2D settings; settings.DragCoefficient = 1.0f;
    const AerodynamicSurfaceSampler2D sample = [](const Vector2&) { return AerodynamicSurfaceSample2D{0, 1.225f, {3,0}}; };
    AerodynamicForceResult2D result;
    R2_REQUIRE(AerodynamicsSimulation2D::EvaluateSurfaceForce(body, sample, settings, result));
    R2_REQUIRE(result.Force.X > 1 && std::abs(result.Force.Y) < 0.0001f);
    body.SetLinearVelocity({3,0});
    R2_REQUIRE(AerodynamicsSimulation2D::EvaluateSurfaceForce(body, sample, settings, result));
    R2_REQUIRE(result.Force.SquareLength() < 1.e-10f);
    body.SetLinearVelocity({6,0});
    R2_REQUIRE(AerodynamicsSimulation2D::EvaluateSurfaceForce(body, sample, settings, result));
    R2_REQUIRE(result.Force.X < -1);
    desc.Shape = std::make_shared<Box2>(Vector2{2,1});
    RigidBody2D rotating(desc); rotating.SetAngularVelocity(1);
    R2_REQUIRE(AerodynamicsSimulation2D::EvaluateSurfaceForce(rotating,
        [](const Vector2&) { return AerodynamicSurfaceSample2D{0, 1.225f, {}}; }, settings, result));
    R2_REQUIRE(result.Torque < 0);
}

R2_TEST("Pressure field rejects invalid samples and bounds acceleration")
{
    RigidBodyDesc2D desc; desc.Shape = std::make_shared<Sphere2>(0.5f);
    RigidBody2D body(desc);
    AerodynamicForceResult2D result;
    R2_REQUIRE(!AerodynamicsSimulation2D::EvaluateSurfaceForce(body, [](const Vector2&) {
        return AerodynamicSurfaceSample2D{std::numeric_limits<float>::quiet_NaN(), 0, {}};
    }, {}, result));
    R2_REQUIRE(AerodynamicsSimulation2D::EvaluateSurfaceForce(body, [](const Vector2& p) {
        return AerodynamicSurfaceSample2D{-1.e6f * p.X, 0, {}};
    }, {}, result));
    R2_REQUIRE(std::abs(result.Force.Length() * body.GetInverseMass() - 80.0f) < 0.001f);
    R2_REQUIRE(result.ClampScale < 1);
}

}
