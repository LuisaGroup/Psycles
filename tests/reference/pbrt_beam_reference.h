// SPDX-License-Identifier: Apache-2.0
#pragma once
namespace pbrt_oracle {
void set_beam(float eta,float g);
struct BeamEntry { float rho,radius,value,cdf,effective; };
struct BeamProfile { float value,pdf,radius,rho; };
BeamEntry entry(int row,int column);
BeamProfile beam(float rho,float sigma,float distance,float u,float reflectance);
float normalized_fresnel(float cosine,float eta,bool radiance);
void finish_beam();
} // namespace pbrt_oracle
