#pragma once

#include "Continuum/PhaseChangeSimulation2D.h"
#include "Render/RenderTypes.h"

namespace Riemann2D::Viewer
{
    constexpr float PhaseChangeDemoTimeScale2D = 1.0f;
    constexpr float PhaseChangeDemoRealtimeCellSize2D = 0.04f;
    constexpr float PhaseChangeDemoHighDetailCellSize2D = 0.02f;
    constexpr Vector2 PhaseChangeSlideTop2D{-1.9f, 2.01f};
    constexpr Vector2 PhaseChangeSlideEnd2D{0.15f, 0.83f};
    constexpr float PhaseChangeFloorLeft2D = -2.2f;
    constexpr float PhaseChangeWallX2D = 1.65f;
    constexpr float PhaseChangeWallHeight2D = 1.55f;

    std::unique_ptr<PhaseChangeSimulation2D> CreatePhaseChangeBoxDemo2D(float cellSize);
    Render::DrawPacket BuildPhaseChangeDraw2D(const PhaseChangeSimulation2D& simulation);
}
