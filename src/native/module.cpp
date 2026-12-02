#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef VITLIB_FAST_OPENMP
#include <omp.h>
#endif

namespace py = pybind11;
namespace {
using U8 = std::uint8_t;
using I32 = std::int32_t;

struct Image {
    int h{}, w{};
    std::vector<U8> v;
    U8& at(int y, int x) { return v[static_cast<std::size_t>(y) * w + x]; }
    U8 at(int y, int x) const { return v[static_cast<std::size_t>(y) * w + x]; }
};
struct Components { int count{}; std::vector<I32> labels; std::vector<int> areas; };
struct DisjointSet {
    std::vector<int> p{0};
    int make() { p.push_back(static_cast<int>(p.size())); return static_cast<int>(p.size()) - 1; }
    int find(int x) { int r=x; while(p[r]!=r)r=p[r]; while(p[x]!=x){int n=p[x];p[x]=r;x=n;} return r; }
    void unite(int a,int b){a=find(a);b=find(b);if(a!=b)p[std::max(a,b)]=std::min(a,b);}
};

int memory_bounded_workers(std::size_t pixels, int requested) {
    // A membrane worker peaks at roughly 12 bytes/pixel (binary work images,
    // labels, component metadata). Keep worker-owned storage under 512 MiB by
    // default; users can lower or raise this explicitly for their machine.
    std::size_t budget_mb = 512;
    if (const char* value = std::getenv("VITLIB_FAST_MEMORY_BUDGET_MB")) {
        char* end = nullptr;
        const auto parsed = std::strtoull(value, &end, 10);
        if (end != value && parsed > 0) budget_mb = parsed;
    }
    const std::size_t per_worker = std::max<std::size_t>(1, pixels * 12);
    const int by_memory = static_cast<int>(std::max<std::size_t>(1, (budget_mb << 20) / per_worker));
    return std::max(1, std::min({requested, by_memory, 8}));
}

auto require_u8_2d(const py::handle& obj,const char* name) {
    auto a=py::array_t<U8,py::array::c_style|py::array::forcecast>::ensure(obj);
    if(!a||a.ndim()!=2)throw py::value_error(std::string(name)+" must be a 2-D uint8-compatible array");
    return a;
}
Image threshold_image(const U8* src,int h,int w,int threshold){
    Image out{h,w,std::vector<U8>(static_cast<std::size_t>(h)*w)};
    for(std::size_t i=0;i<out.v.size();++i)out.v[i]=src[i]>threshold;
    return out;
}
inline bool nwg_delete(const Image& s,int x,int y,int g,bool symmetric){
    const int p0=s.at(y-1,x),p1=s.at(y-1,x+1),p2=s.at(y,x+1),p3=s.at(y+1,x+1);
    const int p4=s.at(y+1,x),p5=s.at(y+1,x-1),p6=s.at(y,x-1),p7=s.at(y-1,x-1);
    const int p[9]={p0,p1,p2,p3,p4,p5,p6,p7,p0};
    const int sum=p0+p1+p2+p3+p4+p5+p6+p7;
    if(sum<=1||sum>=7)return false;
    int transitions=0;for(int i=1;i<9;++i)transitions+=p[i-1]==0&&p[i]==1;
    const bool a=p0+p1+p2+p5==0&&p4+p6==2,b=p2+p3+p4+p7==0&&p0+p6==2;
    bool special=a||b;
    if(symmetric&&g){const bool c=p1+p4+p5+p6==0&&p0+p2==2,d=p0+p3+p6+p7==0&&p2+p4==2;special=c||d;}
    if(transitions!=1&&!special)return false;
    return g==0?(p2+p4)*p0*p6==0:(p0+p6)*p2*p4==0;
}
Image nwg(const Image& input,bool symmetric){
    Image src{input.h+2,input.w+2,std::vector<U8>(static_cast<std::size_t>(input.h+2)*(input.w+2))};
    for(int y=0;y<input.h;++y)std::copy_n(input.v.data()+static_cast<std::size_t>(y)*input.w,input.w,src.v.data()+static_cast<std::size_t>(y+1)*src.w+1);
    Image next=src;int g=1;
    for(;;){g=1-g;int removed=0;next.v=src.v;
#ifdef VITLIB_FAST_OPENMP
        const bool parallel=input.v.size()>=8192&&!omp_in_parallel();
#pragma omp parallel for schedule(static) reduction(+:removed) if(parallel) num_threads(4)
#endif
        for(int y=1;y<src.h-1;++y)for(int x=1;x<src.w-1;++x)if(src.at(y,x)&&nwg_delete(src,x,y,g,symmetric)){next.at(y,x)=0;++removed;}
        src.v.swap(next.v);if(!removed)break;
    }
    Image out{input.h,input.w,std::vector<U8>(input.v.size())};
    for(int y=0;y<input.h;++y)std::copy_n(src.v.data()+static_cast<std::size_t>(y+1)*src.w+1,input.w,out.v.data()+static_cast<std::size_t>(y)*input.w);
    return out;
}
Components connected_components_8(const Image& img){
    Components out{1,std::vector<I32>(img.v.size()),{0}};DisjointSet ds;
    for(int y=0;y<img.h;++y)for(int x=0;x<img.w;++x){std::size_t pos=static_cast<std::size_t>(y)*img.w+x;if(!img.v[pos])continue;
        int ns[4],n=0;if(x&&out.labels[pos-1])ns[n++]=out.labels[pos-1];if(y){auto up=pos-img.w;if(out.labels[up])ns[n++]=out.labels[up];if(x&&out.labels[up-1])ns[n++]=out.labels[up-1];if(x+1<img.w&&out.labels[up+1])ns[n++]=out.labels[up+1];}
        if(!n)out.labels[pos]=ds.make();else{int best=*std::min_element(ns,ns+n);out.labels[pos]=best;for(int i=0;i<n;++i)ds.unite(best,ns[i]);}
    }
    std::vector<int> remap(ds.p.size());for(std::size_t i=1;i<ds.p.size();++i){int root=ds.find(static_cast<int>(i));if(!remap[root])remap[root]=out.count++;remap[i]=remap[root];}
    out.areas.resize(out.count);for(auto& label:out.labels){if(label)label=remap[ds.find(label)];++out.areas[label];}return out;
}
std::vector<int> area_candidates(const Components& cc,int min_area,int max_area,int step){
    std::vector<int>a{0};for(std::size_t i=1;i<cc.areas.size();++i)a.push_back(cc.areas[i]);std::sort(a.begin(),a.end());a.erase(std::unique(a.begin(),a.end()),a.end());
    a.erase(std::remove_if(a.begin(),a.end(),[=](int v){return v<min_area||v>=max_area;}),a.end());std::vector<int>out;for(std::size_t i=0;i<a.size();i+=static_cast<std::size_t>(step))out.push_back(a[i]);return out;
}
std::vector<std::pair<int,int>> disk_offsets(int r){std::vector<std::pair<int,int>>d;for(int y=-r;y<=r;++y)for(int x=-r;x<=r;++x)if(x*x+y*y<=r*r)d.emplace_back(y,x);return d;}
Image dilate_disk(const Image& img,int radius){
    Image out{img.h,img.w,std::vector<U8>(img.v.size())};auto disk=disk_offsets(radius);
    for(int y=0;y<img.h;++y)for(int x=0;x<img.w;++x)if(img.at(y,x))for(auto[dy,dx]:disk){int yy=y+dy,xx=x+dx;if(yy>=0&&yy<img.h&&xx>=0&&xx<img.w)out.at(yy,xx)=1;}return out;
}
struct MembraneRow{double threshold,area,precision,recall,fmeasure,membrane,tip,miss;};
std::vector<MembraneRow> eval_membrane_threshold(const U8* pred,int h,int w,int threshold,const Image& ans,const Image& ans_fat,int radius,int min_area,int max_area,int step_area,bool symmetric){
    Image thin=nwg(threshold_image(pred,h,w,threshold),symmetric);Components cc=connected_components_8(thin);auto candidates=area_candidates(cc,min_area,max_area,step_area);auto disk=disk_offsets(radius);
    std::vector<int>component_miss(cc.count);for(std::size_t p=0;p<thin.v.size();++p)if(cc.labels[p]&&!ans_fat.v[p])++component_miss[cc.labels[p]];
    int membrane=std::accumulate(ans.v.begin(),ans.v.end(),0);std::vector<std::pair<int,int>>ans_points;for(int y=0;y<h;++y)for(int x=0;x<w;++x)if(ans.at(y,x))ans_points.emplace_back(y,x);
    std::vector<MembraneRow>rows;rows.reserve(candidates.size());for(int area:candidates){int miss=0,tip=0;for(int label=1;label<cc.count;++label)if(cc.areas[label]>area)miss+=component_miss[label];
        for(auto[y,x]:ans_points){bool hit=false;for(auto[dy,dx]:disk){int yy=y+dy,xx=x+dx;if(yy<0||yy>=h||xx<0||xx>=w)continue;int label=cc.labels[static_cast<std::size_t>(yy)*w+xx];if(label&&cc.areas[label]>area){hit=true;break;}}tip+=hit;}
        double precision=tip+miss?static_cast<double>(tip)/(tip+miss):0,recall=membrane?static_cast<double>(tip)/membrane:0,f=precision+recall?2*precision*recall/(precision+recall):0;
        rows.push_back({double(threshold),double(area),precision,recall,f,double(membrane),double(tip),double(miss)});
    }return rows;
}
py::array_t<double> membrane_range(py::handle pred_obj,py::handle ans_obj,int radius,const std::vector<int>&thresholds,int min_area,py::object max_area_obj,int step_area,bool symmetric){
    auto pred=require_u8_2d(pred_obj,"pred_img"),ans_a=require_u8_2d(ans_obj,"ans_img");if(pred.shape(0)!=ans_a.shape(0)||pred.shape(1)!=ans_a.shape(1))throw py::value_error("pred_img and ans_img must have the same shape");
    if(radius<0||step_area<=0)throw py::value_error("radius must be >= 0 and step_area must be > 0");int h=pred.shape(0),w=pred.shape(1),max_area=max_area_obj.is_none()?std::numeric_limits<int>::max():max_area_obj.cast<int>();
    // VitLib 3.6.0 applies `symmetric` only to prediction thresholds in the
    // range function; preserve that observable compatibility quirk.
    Image ans=nwg(threshold_image(ans_a.data(),h,w,127),false),ans_fat=dilate_disk(ans,radius);std::vector<std::vector<MembraneRow>>per(thresholds.size());
    const int workers = memory_bounded_workers(static_cast<std::size_t>(h) * w, static_cast<int>(thresholds.size()));
    {py::gil_scoped_release release;
#ifdef VITLIB_FAST_OPENMP
#pragma omp parallel for schedule(dynamic) if(workers>1) num_threads(workers)
#endif
    for(std::ptrdiff_t i=0;i<static_cast<std::ptrdiff_t>(thresholds.size());++i)per[i]=eval_membrane_threshold(pred.data(),h,w,thresholds[i],ans,ans_fat,radius,min_area,max_area,step_area,symmetric);}
    std::size_t count=0;for(auto&r:per)count+=r.size();py::array_t<double>result({static_cast<py::ssize_t>(count),py::ssize_t(8)});auto*dst=result.mutable_data();std::size_t k=0;
    for(auto&rows:per)for(auto&r:rows){double v[8]={r.threshold,r.area,r.precision,r.recall,r.fmeasure,r.membrane,r.tip,r.miss};std::copy(v,v+8,dst+8*k++);}return result;
}
std::vector<std::int64_t> integral(const Image&img){int s=img.w+1;std::vector<std::int64_t>out(static_cast<std::size_t>(img.h+1)*s);for(int y=0;y<img.h;++y){std::int64_t row=0;for(int x=0;x<img.w;++x){row+=img.at(y,x);out[static_cast<std::size_t>(y+1)*s+x+1]=out[static_cast<std::size_t>(y)*s+x+1]+row;}}return out;}
std::int64_t rect_sum(const std::vector<std::int64_t>&ii,int s,int y0,int x0,int y1,int x1){return ii[static_cast<std::size_t>(y1)*s+x1]-ii[static_cast<std::size_t>(y0)*s+x1]-ii[static_cast<std::size_t>(y1)*s+x0]+ii[static_cast<std::size_t>(y0)*s+x0];}
py::array_t<double> membrane_map(py::handle pred_obj,py::handle ans_obj,int threshold,int del_area,bool symmetric,int radius,int eval_size,int map_step){
    auto pred=require_u8_2d(pred_obj,"pred_img"),ans_a=require_u8_2d(ans_obj,"ans_img");if(pred.shape(0)!=ans_a.shape(0)||pred.shape(1)!=ans_a.shape(1))throw py::value_error("pred_img and ans_img must have the same shape");int h=pred.shape(0),w=pred.shape(1);
    if(eval_size<=0||h<eval_size||w<eval_size)throw py::value_error("eval_size must fit inside the image");if(map_step<=0||radius<0)throw py::value_error("map_step must be > 0 and radius must be >= 0");py::array_t<double>result({h,w});
    {py::gil_scoped_release release;Image pred_thin=nwg(threshold_image(pred.data(),h,w,threshold),symmetric),ans=nwg(threshold_image(ans_a.data(),h,w,127),symmetric);Components cc=connected_components_8(pred_thin);Image kept{h,w,std::vector<U8>(pred_thin.v.size())};
        for(std::size_t i=0;i<kept.v.size();++i)kept.v[i]=cc.labels[i]&&cc.areas[cc.labels[i]]>del_area;Image pred_fat=dilate_disk(kept,radius),ans_fat=dilate_disk(ans,radius),tip_mask{h,w,std::vector<U8>(kept.v.size())},miss_mask{h,w,std::vector<U8>(kept.v.size())};
        for(std::size_t i=0;i<kept.v.size();++i){tip_mask.v[i]=pred_fat.v[i]&&ans.v[i];miss_mask.v[i]=kept.v[i]&&!ans_fat.v[i];}auto ia=integral(ans),it=integral(tip_mask),im=integral(miss_mask);int nx=(w-eval_size+map_step-1)/map_step+1,ny=(h-eval_size+map_step-1)/map_step+1,s=w+1;std::vector<double>diff(static_cast<std::size_t>(h+1)*(w+1)),count(diff.size());
        auto add=[&](std::vector<double>&d,int y0,int x0,int y1,int x1,double v){d[static_cast<std::size_t>(y0)*s+x0]+=v;d[static_cast<std::size_t>(y0)*s+x1]-=v;d[static_cast<std::size_t>(y1)*s+x0]-=v;d[static_cast<std::size_t>(y1)*s+x1]+=v;};
        for(int gy=0;gy<ny;++gy)for(int gx=0;gx<nx;++gx){int y1=std::min(gy*map_step+eval_size,h),x1=std::min(gx*map_step+eval_size,w),y0=y1-eval_size,x0=x1-eval_size;auto membrane=rect_sum(ia,s,y0,x0,y1,x1),tip=rect_sum(it,s,y0,x0,y1,x1),miss=rect_sum(im,s,y0,x0,y1,x1);double p=tip+miss?double(tip)/(tip+miss):0,r=membrane?double(tip)/membrane:0,f=p+r?2*p*r/(p+r):0;add(diff,y0,x0,y1,x1,f);add(count,y0,x0,y1,x1,1);}
        auto*dst=result.mutable_data();for(int y=0;y<h;++y)for(int x=0;x<w;++x){std::size_t p=static_cast<std::size_t>(y)*s+x;if(y){diff[p]+=diff[p-s];count[p]+=count[p-s];}if(x){diff[p]+=diff[p-1];count[p]+=count[p-1];}if(y&&x){diff[p]-=diff[p-s-1];count[p]-=count[p-s-1];}dst[static_cast<std::size_t>(y)*w+x]=diff[p]/count[p];}}
    return result;
}
py::array_t<U8> nwg_py(py::handle obj,bool symmetric){auto a=require_u8_2d(obj,"img");int h=a.shape(0),w=a.shape(1);Image in{h,w,std::vector<U8>(static_cast<std::size_t>(h)*w)},out;for(std::size_t i=0;i<in.v.size();++i)in.v[i]=a.data()[i]/255;{py::gil_scoped_release release;out=nwg(in,symmetric);}py::array_t<U8>r({h,w});auto*d=r.mutable_data();for(std::size_t i=0;i<out.v.size();++i)d[i]=out.v[i]*255;return r;}

py::array_t<U8> dilate_py(py::handle obj,int radius){auto a=require_u8_2d(obj,"img");if(radius<0)throw py::value_error("radius must be non-negative");int h=a.shape(0),w=a.shape(1);Image in{h,w,std::vector<U8>(static_cast<std::size_t>(h)*w)},out;for(std::size_t i=0;i<in.v.size();++i)in.v[i]=a.data()[i]!=0;{py::gil_scoped_release release;out=dilate_disk(in,radius);}py::array_t<U8>r({h,w});std::copy(out.v.begin(),out.v.end(),r.mutable_data());return r;}

py::array_t<double> nuclear_eval(py::array_t<I32,py::array::c_style|py::array::forcecast> pred_labels,py::array_t<I32,py::array::c_style|py::array::forcecast> pred_stats,py::array_t<double,py::array::c_style|py::array::forcecast> pred_centroids,const std::vector<int>&areas,py::array_t<I32,py::array::c_style|py::array::forcecast> care_labels,py::array_t<I32,py::array::c_style|py::array::forcecast> care_stats,py::array_t<double,py::array::c_style|py::array::forcecast> care_centroids,py::array_t<I32,py::array::c_style|py::array::forcecast> no_labels,py::array_t<double,py::array::c_style|py::array::forcecast> no_centroids,const std::string&mode,int distance){
    if(pred_labels.ndim()!=2||care_labels.ndim()!=2||no_labels.ndim()!=2)throw py::value_error("label images must be 2-D");if(mode!="inclusion"&&mode!="proximity"&&mode!="iou")throw py::value_error("eval_mode must be 'inclusion', 'proximity' or 'iou'");int h=pred_labels.shape(0),w=pred_labels.shape(1),pred_n=pred_stats.shape(0),care_n=care_stats.shape(0),no_n=no_centroids.shape(0);
    auto pl=pred_labels.unchecked<2>();
    auto ps=pred_stats.unchecked<2>();
    auto pc=pred_centroids.unchecked<2>();
    auto cl=care_labels.unchecked<2>();
    auto cs=care_stats.unchecked<2>();
    auto cc=care_centroids.unchecked<2>();
    auto nl=no_labels.unchecked<2>();
    auto nc=no_centroids.unchecked<2>();
    py::array_t<double>result({static_cast<py::ssize_t>(areas.size()),py::ssize_t(6)});auto out=result.mutable_unchecked<2>();
    const int workers=memory_bounded_workers(static_cast<std::size_t>(h)*w,static_cast<int>(areas.size()));
    py::gil_scoped_release release;
#ifdef VITLIB_FAST_OPENMP
#pragma omp parallel for schedule(dynamic) if(workers>1) num_threads(workers)
#endif
    for(std::ptrdiff_t ai=0;ai<static_cast<std::ptrdiff_t>(areas.size());++ai){int area=areas[ai],retained=0,ignored=0;std::unordered_set<int>correct;
        if(mode=="iou"){std::vector<std::unordered_set<int>>overlap_labels(care_n);std::vector<std::int64_t>overlap(care_n);for(int y=0;y<h;++y)for(int x=0;x<w;++x){int p=pl(y,x),c=cl(y,x);if(c&&p&&ps(p,4)>area){overlap_labels[c].insert(p);++overlap[c];}}double sum=0;for(int c=1;c<care_n;++c)if(!overlap_labels[c].empty()){std::int64_t uni=cs(c,4)-overlap[c];for(int p:overlap_labels[c])uni+=ps(p,4);sum+=double(overlap[c])/uni;}out(ai,0)=care_n>1?sum/(care_n-1):0;for(int j=1;j<6;++j)out(ai,j)=0;continue;}
        for(int p=1;p<pred_n;++p){if(ps(p,4)<=area)continue;++retained;if(mode=="inclusion"){int x=int(pc(p,0)+.5),y=int(pc(p,1)+.5),c=cl(y,x),n=nl(y,x);if(c)correct.insert(c);else if(n)++ignored;}else{float best_c=std::numeric_limits<float>::max(),best_n=std::numeric_limits<float>::max();int best_ci=-1;for(int c=1;c<care_n;++c){double dx=pc(p,0)-cc(c,0),dy=pc(p,1)-cc(c,1);float d=static_cast<float>(dx*dx+dy*dy);if(d<best_c){best_c=d;best_ci=c;}}for(int n=1;n<no_n;++n){double dx=pc(p,0)-nc(n,0),dy=pc(p,1)-nc(n,1);float d=static_cast<float>(dx*dx+dy*dy);if(d<best_n)best_n=d;}if(std::sqrt(best_c)<distance)correct.insert(best_ci);else if(std::sqrt(best_n)<distance)++ignored;}}
        double good=correct.size(),bottom=retained-ignored,care=care_n-1,p=bottom?good/bottom:0,r=care?good/care:0,f=p+r?2*p*r/(p+r):0;out(ai,0)=p;out(ai,1)=r;out(ai,2)=f;out(ai,3)=good;out(ai,4)=bottom;out(ai,5)=care;}
    return result;
}
}
PYBIND11_MODULE(_native,m){
    m.doc()="Native implementation details for vitlib-fast.";
    m.def("nwg",&nwg_py,py::arg("img"),py::arg("symmetric")=false,
          "Apply NWG thinning to one uint8 binary image.");
    m.def("dilate_disk",&dilate_py,py::arg("img"),py::arg("radius")=1,
          "Dilate a binary image with an integer-radius disk.");
    m.def("membrane_range",&membrane_range,
          py::arg("pred_img"),py::arg("ans_img"),py::arg("radius"),
          py::arg("thresholds"),py::arg("min_area"),py::arg("max_area"),
          py::arg("step_area"),py::arg("symmetric"),
          "Evaluate membrane metrics for threshold and area candidates.");
    m.def("membrane_map",&membrane_map,
          py::arg("pred_img"),py::arg("ans_img"),py::arg("threshold"),
          py::arg("del_area"),py::arg("symmetric"),py::arg("radius"),
          py::arg("eval_size"),py::arg("map_step"),
          "Create a dense membrane F-measure map.");
    m.def("nuclear_eval",&nuclear_eval,
          py::arg("pred_labels"),py::arg("pred_stats"),py::arg("pred_centroids"),
          py::arg("areas"),py::arg("care_labels"),py::arg("care_stats"),
          py::arg("care_centroids"),py::arg("no_labels"),
          py::arg("no_centroids"),py::arg("mode"),py::arg("distance"),
          "Evaluate labeled nuclear components for a set of area thresholds.");
    m.def("planned_workers",[](int height,int width,int tasks){return memory_bounded_workers(static_cast<std::size_t>(height)*width,tasks);},
          py::arg("height"),py::arg("width"),py::arg("tasks"),
          "Return the memory-bounded native worker count.");
    m.attr("openmp")=
#ifdef VITLIB_FAST_OPENMP
true;
#else
false;
#endif
}
