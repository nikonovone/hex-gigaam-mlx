#include <fstream>
#include <vector>
#include <chrono>
#include <iostream>
extern "C" void* giga_open(const char*);
extern "C" void giga_close(void*);
extern "C" void giga_trim();
extern "C" int giga_run(void*,const float*,size_t,unsigned char*,size_t);
int main(int argc,char**argv){
 for(int i=0;i<2;i++){
  void* ctx=giga_open("GigaAM.q8");
  if(!ctx)return 1;
  for(int j=1;j<argc;j++){
   std::ifstream f(argv[j],std::ios::binary|std::ios::ate);
   if(!f || f.tellg() > 480000*4 || f.tellg() < 4 || f.tellg()%4) return 2;
   std::vector<float> a(f.tellg()/4);
   f.seekg(0);f.read((char*)a.data(),a.size()*4);
   unsigned char out[65536]={};
   auto start=std::chrono::steady_clock::now();
   auto n=giga_run(ctx,a.data(),a.size(),out,sizeof(out));
   if(n<0)return 3;
   std::cerr<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()<<" ms\n";
   std::cout.write((char*)out,n)<<std::endl;
  }
  giga_trim();
  giga_close(ctx);
 }
}
