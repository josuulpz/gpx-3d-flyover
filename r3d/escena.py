"""Escena de Blender (EEVEE). La lanza ruta3d.py: blender -b --python r3d/escena.py -- CARPETA todos|0,10,20 ancho alto"""
import bpy,sys,os,time,json
import numpy as np
from mathutils import Vector,Matrix
from bpy_extras.object_utils import world_to_camera_view as w2c
DIR,cuales,WW,HH=sys.argv[sys.argv.index('--')+1:][:4];WW,HH=int(WW),int(HH);out=DIR+'/f';os.makedirs(out,exist_ok=True)
B=DIR+'/datos/';G=np.load(B+'guion.npz');M=np.load(B+'mallas.npz');E=json.load(open(B+'escena.json'));ni=E['nieve']
for o in list(bpy.data.objects):bpy.data.objects.remove(o)
sc=bpy.context.scene;sc.render.engine='BLENDER_EEVEE';r=sc.render;r.resolution_x,r.resolution_y=WW,HH;r.resolution_percentage=100
r.image_settings.file_format='JPEG';r.image_settings.quality=95
sc.view_settings.view_transform='AgX' if 0 else 'Standard'
e=sc.eevee;e.taa_render_samples=int(os.environ.get('MUESTRAS','16'))
for k,v in dict(use_shadows=True,use_raytracing=False,shadow_ray_count=1,shadow_step_count=6,shadow_resolution_scale=.6).items():
    if hasattr(e,k):setattr(e,k,v)
def grid(name,X,Y,Z,uvs,skip=None):
    nr,nc=Z.shape;V=np.empty((nr*nc,3),'f4');XX,YY=np.meshgrid(X,Y);V[:,0]=XX.ravel();V[:,1]=YY.ravel();V[:,2]=Z.ravel()
    i=np.arange(nr*nc).reshape(nr,nc);Q=np.stack([i[1:,:-1],i[1:,1:],i[:-1,1:],i[:-1,:-1]],-1).reshape(-1,4)
    if skip is not None:Q=Q[~skip[:-1,:-1].ravel()]
    m=bpy.data.meshes.new(name);m.vertices.add(len(V));m.vertices.foreach_set('co',V.ravel());m.loops.add(Q.size);m.loops.foreach_set('vertex_index',Q.ravel().astype('i4'))
    m.polygons.add(len(Q));m.polygons.foreach_set('loop_start',np.arange(0,Q.size,4,dtype='i4'))
    m.update(calc_edges=True);m.polygons.foreach_set('use_smooth',np.ones(len(Q),bool))
    for n,fn in uvs.items():
        l=m.uv_layers.new(name=n);l.data.foreach_set('uv',np.stack(fn(V[:,0],V[:,1]),1)[Q.ravel()].astype('f4').ravel())
    o=bpy.data.objects.new(name,m);sc.collection.objects.link(o);return o
ox,oy=E['origen']
u=lambda c:(lambda X,Y:((X*10+ox-c[0])/c[2],(Y*10+oy-c[1])/c[3]))
Zc=M['core'].astype('f4')/10;cx,cy=M['cx'],M['cy'];core=grid('core',(cx-ox)/10,(cy-oy)/10,Zc,{'a':u(E['orto']),'b':u(E['fina'])})
fx,fy=M['fx'],M['fy'];FX,FY=np.meshgrid(fx,fy);Zf=M['far']/10
ins=lambda m:(FX>cx[0]+m)&(FX<cx[-1]-m)&(FY>cy[-1]+m)&(FY<cy[0]-m)
Zf=np.where(ins(0),Zf-3.0,Zf);far=grid('far',(fx-ox)/10,(fy-oy)/10,Zf,{'a':u(E['lejos'])},ins(150))
def nieve(o,Z,cs):
    from numpy import gradient
    gy,gx=np.gradient(Z*10.,cs);gy=-gy  # filas de norte a sur
    g=np.hypot(gx,gy);nor=np.where(g>.05,gy/(g+1e-6),0)*-1*np.clip(g/.5,0,1)  # 1 = ladera que mira al norte
    c=((Z*10-ni['manchas'])/max(ni['continua']-ni['manchas'],1)+.38*nor-np.clip((g-1.15)/1.1,0,.55)) if ni else np.full(Z.shape,-9.)
    a=o.data.attributes.new('nieve','FLOAT','POINT');a.data.foreach_set('value',np.clip(c,-9,2).astype('f4').ravel())
nieve(core,Zc,cx[1]-cx[0]);nieve(far,M['far']/10,fx[1]-fx[0])
HAZE=(.66,.75,.86,1)
def mat(name,imgs,fine):
    m=bpy.data.materials.new(name);m.use_nodes=True;t=m.node_tree;t.nodes.clear();N=t.nodes.new;K=t.links.new
    def tex(f,uv):
        n=N('ShaderNodeTexImage');n.image=bpy.data.images.load(B+f);n.extension='CLIP' if uv=='b' else 'EXTEND';q=N('ShaderNodeUVMap');q.uv_map=uv;K(q.outputs[0],n.inputs[0]);return n
    a=tex(imgs[0],'a');c=a.outputs[0]
    if fine:
        b=tex(imgs[1],'b');mx=N('ShaderNodeMix');mx.data_type='RGBA';K(b.outputs[1],mx.inputs[0]);K(c,mx.inputs[6]);K(b.outputs[0],mx.inputs[7]);c=mx.outputs[2]
    hs=N('ShaderNodeHueSaturation');hs.inputs['Saturation'].default_value=1.2;hs.inputs['Value'].default_value=1.22;K(c,hs.inputs['Color'])
    ga=N('ShaderNodeGamma');ga.inputs[1].default_value=.92;K(hs.outputs[0],ga.inputs[0]);c=ga.outputs[0]
    def mth(op,a,b=None,c_=None):
        n=N('ShaderNodeMath');n.operation=op
        for i,v in enumerate((a,b,c_)):
            if v is None:continue
            if isinstance(v,(int,float)):n.inputs[i].default_value=v
            else:K(v,n.inputs[i])
        return n.outputs[0]
    def rng(v,a_,b_,x=0.,y=1.):
        n=N('ShaderNodeMapRange');n.interpolation_type='SMOOTHSTEP';K(v,n.inputs[0]);n.inputs[1].default_value=a_;n.inputs[2].default_value=b_;n.inputs[3].default_value=x;n.inputs[4].default_value=y;return n.outputs[0]
    def mezcla(f_,a_,b_):
        n=N('ShaderNodeMix');n.data_type='RGBA'
        if isinstance(f_,(int,float)):n.inputs[0].default_value=f_
        else:K(f_,n.inputs[0])
        for i,v in((6,a_),(7,b_)):
            if isinstance(v,tuple):n.inputs[i].default_value=v
            else:K(v,n.inputs[i])
        return n.outputs[2]
    bw=N('ShaderNodeRGBToBW');K(c,bw.inputs[0]);lum=bw.outputs[0]
    arb=rng(lum,.05,.17,1.,0.)  # oscuro = arbolado
    if not ni:arb=mth('MULTIPLY',arb,0.)
    gr=N('ShaderNodeCombineColor')
    for i,v in enumerate((1.12,.98,.86)):K(mth('MULTIPLY_ADD',lum,v,.012),gr.inputs[i])
    c=mezcla(mth('MULTIPLY_ADD',arb,.42,.12 if ni else 0.),c,gr.outputs[0])  # bosque de invierno
    at=N('ShaderNodeAttribute');at.attribute_name='nieve';ge=N('ShaderNodeNewGeometry')
    ns=N('ShaderNodeTexNoise');ns.inputs['Scale'].default_value=.09;ns.inputs['Detail'].default_value=8;ns.inputs['Roughness'].default_value=.62;K(ge.outputs['Position'],ns.inputs['Vector'])
    cob=mth('ADD',at.outputs['Fac'],mth('MULTIPLY_ADD',ns.outputs[0],1.5,-.75));cob=mth('ADD',cob,mth('MULTIPLY',lum,.35))
    f_=rng(cob,.30,.72);f_=mth('MULTIPLY',f_,mth('MULTIPLY_ADD',arb,-.50,.97))
    # el relieve fino de la ortofoto se conserva como sombreado de la nieve
    sh=rng(lum,.0,.42,.50,.80);sn=N('ShaderNodeCombineColor')
    for i,v in enumerate((.95,.985,1.05)):K(mth('MULTIPLY',sh,v),sn.inputs[i])
    c=mezcla(f_,c,sn.outputs[0])
    d=N('ShaderNodeBsdfDiffuse');K(c,d.inputs[0]);em=N('ShaderNodeEmission');K(c,em.inputs[0]);em.inputs[1].default_value=.32
    ad=N('ShaderNodeAddShader');K(d.outputs[0],ad.inputs[0]);K(em.outputs[0],ad.inputs[1])
    cd=N('ShaderNodeCameraData');ma=N('ShaderNodeMath');ma.operation='MULTIPLY';ma.inputs[1].default_value=-1/2200.;K(cd.outputs['View Distance'],ma.inputs[0])
    ex=N('ShaderNodeMath');ex.operation='EXPONENT';K(ma.outputs[0],ex.inputs[0]);iv=N('ShaderNodeMath');iv.operation='SUBTRACT';iv.inputs[0].default_value=1;K(ex.outputs[0],iv.inputs[1])
    pw=N('ShaderNodeMath');pw.operation='POWER';pw.inputs[1].default_value=1.4;K(iv.outputs[0],pw.inputs[0])
    hz=N('ShaderNodeEmission');hz.inputs[0].default_value=HAZE;ms=N('ShaderNodeMixShader');K(pw.outputs[0],ms.inputs[0]);K(ad.outputs[0],ms.inputs[1]);K(hz.outputs[0],ms.inputs[2])
    o=N('ShaderNodeOutputMaterial');K(ms.outputs[0],o.inputs[0]);return m
core.data.materials.append(mat('mc',['orto.jpg','fina.jpg'],True));far.data.materials.append(mat('mf',['lejos.jpg'],False))
# cielo: degradado por elevación
w=bpy.data.worlds.new('w');sc.world=w;w.use_nodes=True;t=w.node_tree;N=t.nodes.new;K=t.links.new
tc=N('ShaderNodeTexCoord');sp=N('ShaderNodeSeparateXYZ');K(tc.outputs['Generated'],sp.inputs[0]);cr=N('ShaderNodeValToRGB');K(sp.outputs[2],cr.inputs[0])
cr.color_ramp.elements[0].position=0;cr.color_ramp.elements[0].color=HAZE;cr.color_ramp.elements[1].position=.45;cr.color_ramp.elements[1].color=(.10,.27,.62,1)
bg=t.nodes['Background'];K(cr.outputs[0],bg.inputs[0]);bg.inputs[1].default_value=1.0
su=bpy.data.lights.new('sol','SUN');su.energy=2.35;su.color=(1,.92,.78);su.angle=.01;so=bpy.data.objects.new('sol',su);sc.collection.objects.link(so)
so.rotation_euler=Vector((-.55,-.75,.62)).to_track_quat('Z','Y').to_euler()  # luz del suroeste, 34° de altura
# ruta: tubo con atributos s y estado
R=G['ruta'].copy();R[:,2]+=.35;s=G['s'];est=G['est'];k=8;T=np.gradient(R,axis=0);T/=np.linalg.norm(T,axis=1)[:,None]+1e-9
A1=np.cross(T,[0,0,1.]);A1/=np.linalg.norm(A1,axis=1)[:,None]+1e-9;A2=np.cross(A1,T);ph=np.arange(k)*2*np.pi/k;rad=.33
V=(R[:,None]+rad*(np.cos(ph)[None,:,None]*A1[:,None]+np.sin(ph)[None,:,None]*A2[:,None])).reshape(-1,3)
i=np.arange(len(R)*k).reshape(-1,k);j=np.roll(i,-1,1);Q=np.stack([i[:-1],j[:-1],j[1:],i[1:]],-1).reshape(-1,4)
fV=lambda rr:(R[:,None]+rr*(np.cos(ph)[None,:,None]*A1[:,None]+np.sin(ph)[None,:,None]*A2[:,None])).reshape(-1,3)
m=bpy.data.meshes.new('ruta');m.from_pydata(V.tolist(),[],Q.tolist());ro=bpy.data.objects.new('ruta',m);sc.collection.objects.link(ro)
ro.shape_key_add(name='B');kk=ro.shape_key_add(name='G');kk.data.foreach_set('co',(fV(float(G['gordo']))+np.array([0,0,1.0])).astype('f4').ravel())
for n,v in(('s',s),('dup',G['dup']),('est',(est>0).astype(float))):
    a=m.attributes.new(n,'FLOAT','POINT');a.data.foreach_set('value',np.repeat(v,k).astype('f4'))
mt=bpy.data.materials.new('mr');mt.use_nodes=True;mt.surface_render_method='BLENDED';mt.use_backface_culling=True;t=mt.node_tree;t.nodes.clear();N=t.nodes.new;K=t.links.new
a=N('ShaderNodeAttribute');a.attribute_name='s';b=N('ShaderNodeAttribute');b.attribute_name='est'
head=N('ShaderNodeValue');gt=N('ShaderNodeMath');gt.operation='GREATER_THAN';K(a.outputs['Fac'],gt.inputs[0]);K(head.outputs[0],gt.inputs[1])
cx=N('ShaderNodeMix');cx.data_type='RGBA';K(b.outputs['Fac'],cx.inputs[0]);cx.inputs[6].default_value=(1,.13,.01,1);cx.inputs[7].default_value=(1,.62,.02,1)
c2=N('ShaderNodeMix');c2.data_type='RGBA';K(gt.outputs[0],c2.inputs[0]);K(cx.outputs[2],c2.inputs[6]);c2.inputs[7].default_value=(.015,.045,.13,1) if ni else (1,1,1,1)
em=N('ShaderNodeEmission');K(c2.outputs[2],em.inputs[0]);tr=N('ShaderNodeBsdfTransparent');mf=N('ShaderNodeMath');mf.operation='MULTIPLY';du=N('ShaderNodeAttribute');du.attribute_name='dup';md=N('ShaderNodeMath');md.operation='MULTIPLY_ADD';md.inputs[1].default_value=.6;md.inputs[2].default_value=.4;K(du.outputs['Fac'],md.inputs[0]);K(md.outputs[0],mf.inputs[1]);K(gt.outputs[0],mf.inputs[0])
ms=N('ShaderNodeMixShader');K(mf.outputs[0],ms.inputs[0]);K(em.outputs[0],ms.inputs[1]);K(tr.outputs[0],ms.inputs[2]);o=N('ShaderNodeOutputMaterial');K(ms.outputs[0],o.inputs[0]);m.materials.append(mt);ro.visible_shadow=False
cd=bpy.data.cameras.new('c');cd.sensor_width=36;cd.lens=28;cd.clip_start=.5;cd.clip_end=6000;co=bpy.data.objects.new('c',cd);sc.collection.objects.link(co);sc.camera=co
PO=E['sitios'];dg=bpy.context.evaluated_depsgraph_get()
cam,tgt,mk,q=G['cam'],G['tgt'],G['marca'],G['q']
tt=time.time();lista=range(len(q)) if cuales=='todos' else [min(int(v),len(q)-1) for v in cuales.split(',')]
for f in lista:
    fn=f'{out}/{f:05d}.jpg'
    c=Vector(cam[f]);d=(Vector(tgt[f])+Vector((0,0,1.5))-c).to_track_quat('-Z','Y');co.matrix_world=Matrix.LocRotScale(c,d,None)
    p=Vector(mk[f])+Vector((0,0,1.2));dc=(p-c).length;ss=max(dc/60.,.8)
    head.outputs[0].default_value=float(q[f]) if G['fase'][f]>0 else -1.
    kk.value=min(1,max(0,(dc-65)/300));bpy.context.view_layer.update();J={}
    for n,(X_,Y_,Z_) in list(PO.items()):
        P=Vector(((X_-ox)/10,(Y_-oy)/10,Z_/10+1.0));v=w2c(sc,co,P);D_=P-c;hit=sc.ray_cast(dg,c,D_.normalized(),distance=D_.length-2.5)
        J[n]=[v.x,v.y,v.z*10,bool(hit[0]) and hit[4].name in('core','far')]
    v=w2c(sc,co,Vector(mk[f])+Vector((0,0,.5)));J['_marca']=[v.x,v.y,v.z*10]
    json.dump(J,open(fn[:-3]+'json','w'))
    if os.path.exists(fn):continue  # se puede reanudar
    ti=time.time();r.filepath=fn[:-4]+'.tmp.jpg';bpy.ops.render.render(write_still=True);os.replace(r.filepath,fn);print('t',f,round(time.time()-ti,2))
print('SEG/FOTOGRAMA',round((time.time()-tt)/len(lista),2))
