#version 330
in vec3 normal, point, tint;
in vec2 uv;
out vec4 frag;
uniform vec3 sun, cam;
void main(){
    vec3 n=normalize(normal), v=normalize(cam-point);
    float nl=dot(n,sun), fres=pow(1.-max(dot(v,n),0.),3.);
    float spec=pow(max(0.,dot(n,normalize(sun+v))),54.);
    vec3 base=tint;
    if(tint.r<0.){
        vec2 q=uv*vec2(12.,10.);
        vec2 aa=max(fwidth(q)*.72,.004);
        vec2 line=smoothstep(vec2(.018)-aa,vec2(.018)+aa,abs(fract(q+.5)-.5));
        float fine=smoothstep(.025-aa.y*3.,.025+aa.y*3.,abs(fract(q.y*3.+.5)-.5));
        base=mix(vec3(.43,.58,.68),vec3(.055,.127,.27),line.x*line.y);
        base+=.055*(1.-fine)+.035*sin(34.*floor(q.x)+floor(q.y));
        base+=vec3(.05,.14,.27)*fres;
    }
    vec3 light=vec3(1.,.93,.81)*(.15+max(nl,0.))+
         vec3(.17,.26,.39)*(.76-.53*n.z);
    vec3 c=base*light+vec3(1.,.88,.62)*spec*.68+vec3(.1,.15,.23)*fres;
    frag=vec4(c,1);
}
