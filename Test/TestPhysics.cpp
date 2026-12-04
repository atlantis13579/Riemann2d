#include "Test.h"
#include "Collision/Box2.h"
#include "Collision/Sphere2.h"
#include "Collision/Contact2.h"
#include "Dynamics/Constraints2D.h"
#include "Dynamics/ContactSolver2D.h"
#include "Dynamics/LinearAlgebraBackend2D.h"
#include "Dynamics/RigidBody2D.h"
#include "Maths/Maths.h"

#include <cmath>
#include <memory>
#include <vector>

using namespace Riemann2D;

R2_TEST("Primitive shapes compute planar mass properties")
{
    const Box2 box({2.0f, 1.0f});
    const MassProperties2 boxMass = box.ComputeMass(3.0f);
    R2_REQUIRE(NearlyEqual(boxMass.Mass, 24.0f));
    R2_REQUIRE(NearlyEqual(boxMass.Inertia, 40.0f));

    const Sphere2 sphere(2.0f);
    const MassProperties2 sphereMass = sphere.ComputeMass(1.0f);
    R2_REQUIRE(NearlyEqual(sphereMass.Mass, 4.0f * Pi));
    R2_REQUIRE(NearlyEqual(sphereMass.Inertia, 8.0f * Pi));
}

namespace TestConstraintsCases
{
using namespace Riemann2D;

namespace
{
    std::unique_ptr<RigidBody2D> MakeConstraintBody(BodyType2D type, const Vector2& position)
    {
        RigidBodyDesc2D description;
        description.Type = type;
        description.Shape = std::make_shared<Box2>(Vector2{0.25f, 0.25f});
        description.Transform.Position = position;
        return std::make_unique<RigidBody2D>(description);
    }
}

R2_TEST("Revolute and prismatic constraints remove forbidden position error")
{
    std::unique_ptr<Riemann2D::RigidBody2D> anchor = MakeConstraintBody(BodyType2D::Static, Vector2::Zero());
    std::unique_ptr<Riemann2D::RigidBody2D> revoluteBody = MakeConstraintBody(BodyType2D::Dynamic, Vector2::Zero());
    RevoluteConstraintDesc2D revoluteDescription;
    revoluteDescription.BodyA = anchor.get();
    revoluteDescription.BodyB = revoluteBody.get();
    RevoluteConstraint2D revolute(revoluteDescription);
    revoluteBody->SetTransform({{1.0f, -0.8f}, 0.0f});
    for (int iteration = 0; iteration < 20; ++iteration)
    {
        revolute.SolvePosition();
    }
    R2_REQUIRE(revoluteBody->GetTransform().Position.Length() < 0.03f);

    std::unique_ptr<Riemann2D::RigidBody2D> sliderBody = MakeConstraintBody(BodyType2D::Dynamic, {0.0f, 2.0f});
    PrismaticConstraintDesc2D prismaticDescription;
    prismaticDescription.BodyA = anchor.get();
    prismaticDescription.BodyB = sliderBody.get();
    prismaticDescription.LocalAxisA = Vector2::UnitX();
    PrismaticConstraint2D prismatic(prismaticDescription);
    for (int iteration = 0; iteration < 20; ++iteration)
    {
        prismatic.SolvePosition();
    }
    R2_REQUIRE(std::abs(sliderBody->GetTransform().Position.Y) < 0.03f);
}

}

namespace TestSolversCases
{
using namespace Riemann2D;

namespace
{
    struct SolverRun
    {
        Vector2 Velocity;
        float Residual = 0.0f;
    };

    SolverRun RunSingleContact(ContactSolverType2D type, SolverBackend2D backend)
    {
        const std::shared_ptr<Riemann2D::Box2> shape = std::make_shared<Box2>(Vector2{1.0f, 1.0f});
        RigidBodyDesc2D groundDescription;
        groundDescription.Type = BodyType2D::Static;
        groundDescription.Shape = shape;
        RigidBody2D ground(groundDescription);

        RigidBodyDesc2D bodyDescription;
        bodyDescription.Shape = shape;
        bodyDescription.Transform.Position = {0.0f, 1.8f};
        bodyDescription.LinearVelocity = {1.5f, -3.0f};
        RigidBody2D body(bodyDescription);
        Contact2 contact;
        R2_REQUIRE(GenerateContact(ground, body, contact));
        std::vector<Contact2> contacts{contact};
        ContactSolver2D solver;
        solver.Solve(contacts, type, backend, 8);
        return {body.GetLinearVelocity(), solver.GetLastResidual()};
    }
}

R2_TEST("Scalar and SIMD dense linear algebra backends agree")
{
    constexpr int size = 7;
    float matrix[size * size]{};
    float vector[size]{};
    for (int row = 0; row < size; ++row)
    {
        vector[row] = 0.25f * static_cast<float>(row + 1);
        for (int column = 0; column < size; ++column)
        {
            matrix[row * size + column] =
                static_cast<float>(((row + 3) * (column + 5)) % 11 - 5) * 0.2f;
        }
    }
    float scalar[size]{};
    float simd[size]{};
    DenseMatrixVectorMultiply(matrix, vector, scalar, size, SolverBackend2D::ScalarCPU);
    DenseMatrixVectorMultiply(matrix, vector, simd, size, SolverBackend2D::SIMDCPU);
    for (int index = 0; index < size; ++index)
    {
        R2_REQUIRE(NearlyEqual(scalar[index], simd[index], 1.0e-5f));
    }
    R2_REQUIRE(NearlyEqual(Dot(vector, vector, size, SolverBackend2D::ScalarCPU),
                           Dot(vector, vector, size, SolverBackend2D::SIMDCPU), 1.0e-5f));
}

R2_TEST("Sequential impulse scalar and SIMD selections produce matching contact response")
{
    const SolverRun scalar = RunSingleContact(ContactSolverType2D::SequentialImpulse,
                                               SolverBackend2D::ScalarCPU);
    const SolverRun simd = RunSingleContact(ContactSolverType2D::SequentialImpulse,
                                             SolverBackend2D::SIMDCPU);
    R2_REQUIRE(scalar.Velocity.Y >= -1.0e-4f);
    R2_REQUIRE((scalar.Velocity - simd.Velocity).Length() < 1.0e-5f);
}

R2_TEST("LCP solver satisfies complementarity with scalar and SIMD backends")
{
    const SolverRun scalar = RunSingleContact(ContactSolverType2D::LCP,
                                               SolverBackend2D::ScalarCPU);
    const SolverRun simd = RunSingleContact(ContactSolverType2D::LCP,
                                             SolverBackend2D::SIMDCPU);
    R2_REQUIRE(scalar.Velocity.Y >= -1.0e-4f);
    R2_REQUIRE(simd.Velocity.Y >= -1.0e-4f);
    R2_REQUIRE(scalar.Residual < 1.0e-4f);
    R2_REQUIRE(simd.Residual < 1.0e-4f);
    R2_REQUIRE((scalar.Velocity - simd.Velocity).Length() < 1.0e-4f);
}

}
