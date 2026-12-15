#version 330
in vec2 ndc;
out vec4 frag;
uniform vec3 eye, forward, right, up, sun;
uniform sampler2D land, clouds;
uniform mat3 world;
uniform float tanHalf, aspect;
const float R=6378.137;
vec2 uv(vec3 n) {
    vec3 p=world*n;
    return vec2(.5+atan(p.y,p.x)*.159154943,.5-asin(clamp(p.z,-1.,1.))*.318309886);
}
// hash12 from Dave Hoskins, "Hash without Sine" (https://www.shadertoy.com/view/4djSRW).
// MIT License, Copyright (c) 2014 David Hoskins.
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software
// and associated documentation files (the "Software"), to deal in the Software without
// restriction, including without limitation the rights to use, copy, modify, merge, publish,
// distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions: The above copyright notice
// and this permission notice shall be included in all copies or substantial portions of the
// Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE
// AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
// DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
float hash(vec2 p) {
    vec3 p3=fract(vec3(p.xyx)*.1031);
    p3+=dot(p3,p3.yzx+33.33);return fract((p3.x+p3.y)*p3.z);
}
void main(){
    vec3 d=normalize(forward+tanHalf*(ndc.x*aspect*right+ndc.y*up));
    float b=dot(eye,d),h=length(eye-b*d)-R;
    float limb=exp(-max(0.,h)*.025);
    vec3 c,air=vec3(.19,.56,1.);
    if(h<0. && b<0.){
        float dist=-b-sqrt(-h*(2.*R+h));
        vec3 n=normalize(eye+d*dist);
        float mu=max(.002,dot(n,-d)), light=smoothstep(-.09,.55,dot(n,sun));
        vec2 st=uv(n);
        float lod=clamp(-.4+log2(.00027*dist/mu),0.,4.);
        vec3 albedo=textureLod(land,st,lod).rgb;
        float water=1.-smoothstep(.055,.19,albedo.r);
        vec3 sea=vec3(.004,.03,.095)+albedo*vec3(.34,.48,.72);
        vec3 ground=mix(albedo*vec3(.84,.88,.93),sea,water);
        float glint=pow(max(0.,dot(reflect(d,n),sun)),44.);
        ground+=vec3(1.,.84,.6)*glint*water*.6;
        vec3 nc=normalize(eye+d*(-b-sqrt((7.-h)*(2.*R+7.+h))));
        vec2 cuv=uv(nc);
        float cloud=textureLod(clouds,cuv,lod).r;
        float shade=textureLod(clouds,uv(normalize(n+sun*.0016)),lod+.6).r;
        c=mix(ground*(1.-.47*shade),vec3(.94,.972,1.),smoothstep(.012,.77,cloud));
        c*=.095+1.*light;
        float haze=.055+.86*pow(1.-mu,3.);
        c=mix(c,air*(.1+.84*light),haze);
        c+=vec3(.45,.28,.12)*exp(h*.067)*light;
    }else{
        vec2 q=uv(d)*vec2(3600.,1800.);
        float l=hash(floor(q));
        float star=pow(l,90.)*(1.-smoothstep(.03,.41,length(fract(q)-.5)));
        c=vec3(.004,.009,.023)+star*vec3(.45,.54,.65);
        if(b<0.) c+=limb*mix(vec3(.055,.29,.8),vec3(.66,.89,1.),pow(limb,5.))*
            (.12+.93*smoothstep(-.1,.49,dot(normalize(eye-b*d),sun)));
    }
    frag=vec4(c*(1.-.17*dot(ndc,ndc))+(hash(gl_FragCoord.xy)-.5)/255.,1);
}
