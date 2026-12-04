// Shared HLSL/Metal source. Platform headers provide buffer and entry-point syntax.
R"SHADER(
float4 MIdentity()
{
    return float4(1, 0, 0, 1);
}
float4 MTranspose(float4 a)
{
    return a.xzyw;
}
float4 MMultiply(float4 a, float4 b)
{
    return float4(a.x*b.x+a.y*b.z, a.x*b.y+a.y*b.w, a.z*b.x+a.w*b.z, a.z*b.y+a.w*b.w);
}
float2 MApply(float4 a, float2 v)
{
    return float2(a.x*v.x+a.y*v.y, a.z*v.x+a.w*v.y);
}
float MDet(float4 a)
{
    return a.x*a.w-a.y*a.z;
}
float4 MOuter(float2 a, float2 b)
{
    return float4(a.x*b.x, a.x*b.y, a.y*b.x, a.y*b.y);
}
float2 Read2(BUFFER b, uint i)
{
    return float2(ReadFloat(b, i), ReadFloat(b, i+1));
}
float4 Read4(BUFFER b, uint i)
{
    return float4(ReadFloat(b,i), ReadFloat(b,i+1), ReadFloat(b,i+2), ReadFloat(b,i+3));
}
void Write2(BUFFER b, uint i, float2 v)
{
    WriteFloat(b,i,v.x);
    WriteFloat(b,i+1,v.y);
}
void Write4(BUFFER b, uint i, float4 v)
{
    WriteFloat(b,i,v.x);
    WriteFloat(b,i+1,v.y);
    WriteFloat(b,i+2,v.z);
    WriteFloat(b,i+3,v.w);
}
float Weight(int i, float f)
{
    return i == 0 ? 0.5*(1.5-f)*(1.5-f) : i == 1 ? 0.75-(f-1)*(f-1) : 0.5*(f-0.5)*(f-0.5);
}
float Liquid(float h, PARAMS)
{
    return clamp((h-PF(data,12))/PF(data,13), 0.0, 1.0);
}
float Temperature(float h, PARAMS)
{
    return h-PF(data,13)*Liquid(h,data);
}
float4 Relax(float4 f, float h, PARAMS)
{
    float liquid = Liquid(h,data);
    if (liquid <= 0)
    {
        return f;
    }
    float a = f.x*f.x+f.z*f.z, b = f.x*f.y+f.z*f.w, c = f.y*f.y+f.w*f.w;
    float angle = abs(b)+abs(a-c) > 0 ? 0.5*atan2(2*b,a-c) : 0;
    float co = cos(angle), si = sin(angle);
    float4 v = float4(co,-si,si,co);
    float2 first = MApply(f,float2(co,si)), second = MApply(f,float2(-si,co));
    float2 stretch = max(float2(length(first),length(second)),float2(1.e-6,1.e-6));
    float2 direction = first/stretch.x;
    float4 u = stretch.x <= 1.e-6 ? MIdentity() : float4(direction.x,-direction.y,direction.y,direction.x);
    float dilation = sqrt(max(1.e-6,MDet(f)));
    float relax = 1-exp(-PF(data,17)*liquid*PF(data,9));
    stretch = stretch*(1-relax)+dilation*relax;
    stretch *= dilation/sqrt(stretch.x*stretch.y);
    return MMultiply(MMultiply(u,float4(stretch.x,0,0,stretch.y)),MTranspose(v));
}

KERNEL(PhaseClear)
{
    uint id = THREAD_ID;
    if (id < (uint)(PI(constants,1)*PI(constants,2)))
    {
        WriteUInt(b2,id,0xffffffffu);
    }
}

KERNEL(PhasePrepare)
{
    uint id = THREAD_ID;
    if (id >= (uint)PI(constants,0))
    {
        return;
    }
    uint p = id*13;
    float4 f = Read4(b0,p+4), c = Read4(b0,p+8);
    float solid = 1-Liquid(ReadFloat(b0,p+12),constants);
    float4 b = MMultiply(f,MTranspose(f));
    float4 stress = (b-MIdentity()*(0.5*(b.x+b.w)))*(PF(constants,14)*solid*solid)
        + MIdentity()*(PF(constants,15)*(MDet(f)-1)) + (c+MTranspose(c))*PF(constants,16);
    float dx = PF(constants,8);
    Write4(b4,id*4,c-stress*(4*PF(constants,9)/(dx*dx)));
    float2 q = (Read2(b0,p)-float2(PF(constants,4),PF(constants,5)))/dx;
    int x = (int)floor(q.x-0.5), y = (int)floor(q.y-0.5);
    WriteUInt(b3,id,Exchange(b2,x+y*PI(constants,1),id));
}

KERNEL(PhaseOrder)
{
    uint id = THREAD_ID;
    if (id >= (uint)(PI(constants,1)*PI(constants,2)))
    {
        return;
    }
    // Deterministic lists keep transfers independent of GPU scheduling.
    int current = (int)ReadUInt(b2,id), sorted = -1;
    while (current >= 0)
    {
        int following = (int)ReadUInt(b3,current);
        int previous = -1, cursor = sorted;
        while (cursor >= 0 && cursor < current)
        {
            previous = cursor;
            cursor = (int)ReadUInt(b3,cursor);
        }
        WriteUInt(b3,current,(uint)cursor);
        if (previous < 0)
        {
            sorted = current;
        }
        else
        {
            WriteUInt(b3,previous,(uint)current);
        }
        current = following;
    }
    WriteUInt(b2,id,(uint)sorted);
}

KERNEL(PhaseGrid)
{
    uint id = THREAD_ID;
    int width = PI(constants,1), height = PI(constants,2);
    if (id >= (uint)(width*height))
    {
        return;
    }
    int x = (int)id%width, y = (int)id/width;
    float dx = PF(constants,8), dt = PF(constants,9);
    float mass = 0, enthalpy = 0;
    float2 velocity = float2(0,0), origin = float2(PF(constants,4),PF(constants,5));
    for (int by = max(0,y-2); by <= y; ++by)
    {
        for (int bx = max(0,x-2); bx <= x; ++bx)
        {
            for (int index = (int)ReadUInt(b2,bx+by*width); index >= 0; index = (int)ReadUInt(b3,index))
            {
                uint p = (uint)index*13;
                float2 f = (Read2(b0,p)-origin)/dx-float2(bx,by);
                float weight = Weight(x-bx,f.x)*Weight(y-by,f.y);
                float2 offset = (float2(x-bx,y-by)-f)*dx;
                mass += weight;
                enthalpy += weight*ReadFloat(b0,p+12);
                velocity += weight*(Read2(b0,p+2)+MApply(Read4(b4,index*4),offset));
            }
        }
    }
    if (mass > 0)
    {
        velocity /= mass;
        enthalpy /= mass;
        velocity.y -= PF(constants,11)*dt;
        float elevation = max(0.0,origin.y+y*dx-PF(constants,10));
        if (elevation <= 0.6*dx)
        {
            velocity.y = max(0.0,velocity.y);
            velocity.x *= exp(-dt*PF(constants,23));
        }
        if ((x < 2 && velocity.x < 0) || (x >= width-2 && velocity.x > 0))
        {
            velocity.x = 0;
        }
        if (y >= height-2 && velocity.y > 0)
        {
            velocity.y = 0;
        }
    }
    Write2(b1,id*5,velocity);
    WriteFloat(b1,id*5+2,mass);
    WriteFloat(b1,id*5+3,enthalpy);
    WriteFloat(b1,id*5+4,0);
}

KERNEL(PhaseHeat)
{
    uint id = THREAD_ID;
    int width = PI(constants,1), height = PI(constants,2);
    if (id >= (uint)(width*height))
    {
        return;
    }
    float mass = ReadFloat(b1,id*5+2);
    if (mass <= 0)
    {
        return;
    }
    int x = (int)id%width, y = (int)id/width;
    float dx = PF(constants,8), dt = PF(constants,9);
    float temperature = Temperature(ReadFloat(b1,id*5+3),constants), heat = 0;
    for (int direction = 0; direction < 4; ++direction)
    {
        int nx = x+(direction == 0 ? -1 : direction == 1 ? 1 : 0);
        int ny = y+(direction == 2 ? -1 : direction == 3 ? 1 : 0);
        if (nx >= 0 && nx < width && ny >= 0 && ny < height)
        {
            uint next = (uint)(nx+ny*width)*5;
            float otherMass = ReadFloat(b1,next+2);
            heat += dt*PF(constants,18)/(dx*dx)*min(mass,otherMass)*
                (Temperature(ReadFloat(b1,next+3),constants)-temperature);
        }
    }
    float elevation = max(0.0,PF(constants,5)+y*dx-PF(constants,10));
    if (PI(constants,3) == 1)
    {
        heat += dt*mass*PF(constants,19)*exp(-elevation/0.48)*(PF(constants,20)-temperature);
    }
    else if (PI(constants,3) == 2)
    {
        heat += dt*mass*PF(constants,21)*(1+1.63636*exp(-elevation/0.15))*(PF(constants,22)-temperature);
    }
    WriteFloat(b1,id*5+4,heat);
}

KERNEL(PhaseParticles)
{
    uint id = THREAD_ID;
    if (id >= (uint)PI(constants,0))
    {
        return;
    }
    uint p = id*13;
    float dx = PF(constants,8), dt = PF(constants,9);
    float2 origin = float2(PF(constants,4),PF(constants,5));
    float2 position = Read2(b0,p), q = (position-origin)/dx;
    int bx = (int)floor(q.x-0.5), by = (int)floor(q.y-0.5);
    float2 f = q-float2(bx,by), velocity = float2(0,0);
    float4 affine = float4(0,0,0,0);
    float heat = 0, minimumHeat = 3.402823e38, maximumHeat = -3.402823e38;
    for (int y = 0; y < 3; ++y)
    {
        for (int x = 0; x < 3; ++x)
        {
            float weight = Weight(x,f.x)*Weight(y,f.y);
            uint node = (uint)(bx+x+(by+y)*PI(constants,1))*5;
            float mass = ReadFloat(b1,node+2);
            if (weight > 0 && mass > 0)
            {
                float2 v = Read2(b1,node), offset = (float2(x,y)-f)*dx;
                velocity += weight*v;
                affine += MOuter(v,offset)*(4*weight/(dx*dx));
                float delta = ReadFloat(b1,node+4)/mass;
                heat += weight*delta;
                minimumHeat = min(minimumHeat,ReadFloat(b1,node+3)+delta);
                maximumHeat = max(maximumHeat,ReadFloat(b1,node+3)+delta);
            }
        }
    }
    float enthalpy = clamp(ReadFloat(b0,p+12)+heat,minimumHeat,maximumHeat);
    float4 deformation = Relax(MMultiply(MIdentity()+affine*dt,Read4(b0,p+4)),enthalpy,constants);
    position += velocity*dt;
    float2 lower = origin+1.5*dx;
    lower.y = max(lower.y,PF(constants,10)+0.25*dx);
    float2 upper = float2(PF(constants,6),PF(constants,7))-1.5*dx;
    float2 bounded = clamp(position,lower,upper);
    if (bounded.x != position.x)
    {
        velocity.x = 0;
    }
    if (bounded.y != position.y)
    {
        velocity.y = 0;
    }
    Write2(b0,p,bounded);
    Write2(b0,p+2,velocity);
    Write4(b0,p+4,deformation);
    Write4(b0,p+8,affine);
    WriteFloat(b0,p+12,enthalpy);
}
)SHADER"
