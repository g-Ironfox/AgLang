/* Windows benchmark host. The SDK and ctypes hosts load the identical DLL. */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "aglang_c_runtime.h"
#include "generated_bytecode.h"
#define FN __attribute__((noinline,noipa))
FN int64_t native_identity(int n) { return n + 1; }
FN int64_t native_sum(int n) { int64_t s=0; for(int i=0;i<n;++i)s+=i; return s; }
FN int64_t native_branch(int n) { int64_t s=0; for(int i=0;i<n;++i){if(i%3==0)s+=i*7;else s-=i;}return s; }
FN int64_t native_array(int n) { int64_t a[2048]; int64_t s=0;for(int i=0;i<n;++i)a[i]=i*3+1;for(int i=0;i<n;++i)s+=a[i];return s; }
FN int64_t native_fib(int n) { if(n<2)return n;return native_fib(n-1)+native_fib(n-2); }
static int64_t native_call(int id,int n) { switch(id){case ID_identity:return native_identity(n);case ID_sum:return native_sum(n);case ID_branch:return native_branch(n);case ID_array:return native_array(n);case ID_fib:return native_fib(n);default:abort();} }
static double now(void) { LARGE_INTEGER c,f;QueryPerformanceCounter(&c);QueryPerformanceFrequency(&f);return (double)c.QuadPart/(double)f.QuadPart; }
static void memory(const char *name) { PROCESS_MEMORY_COUNTERS_EX p;memset(&p,0,sizeof(p));p.cb=sizeof(p);if(!GetProcessMemoryInfo(GetCurrentProcess(),(PROCESS_MEMORY_COUNTERS*)&p,sizeof(p)))abort();printf("\"%s\":{\"rss\":%llu,\"peak_rss\":%llu,\"private\":%llu}",name,(unsigned long long)p.WorkingSetSize,(unsigned long long)p.PeakWorkingSetSize,(unsigned long long)p.PrivateUsage); }
static void fail(const char *s) { fprintf(stderr,"%s\n",s);exit(2); }
static AgVM *(*create_vm)(const AgFunction*,size_t,size_t,char*,size_t);
static int (*execute_vm)(AgVM*,size_t,const int64_t*,size_t,int64_t*,size_t,char*,size_t);
static int (*alloc_vm)(AgVM*,size_t,int64_t*,char*,size_t);
static int (*write_vm)(AgVM*,int64_t,size_t,int64_t,char*,size_t);
static int (*read_vm)(AgVM*,int64_t,size_t,int64_t*,char*,size_t);
static int (*free_vm)(AgVM*,int64_t,char*,size_t);
static void (*destroy_vm)(AgVM*);
static void bind(HMODULE h) {
#define LOAD(target,name) do{FARPROC proc=GetProcAddress(h,name);_Static_assert(sizeof(proc)==sizeof(target),"pointer size mismatch");if(!proc)fail(name);memcpy(&(target),&proc,sizeof(target));}while(0)
 LOAD(create_vm,"ag_vm_create");LOAD(execute_vm,"ag_vm_execute");LOAD(alloc_vm,"ag_vm_alloc");LOAD(write_vm,"ag_vm_write");LOAD(read_vm,"ag_vm_read");LOAD(free_vm,"ag_vm_free");LOAD(destroy_vm,"ag_vm_destroy");
#undef LOAD
}
static volatile int64_t sink;
static double batch(AgVM *vm,int id,int n,size_t calls,char *error) { int64_t arg=n,r=0;double t=now();for(size_t i=0;i<calls;++i){if(vm){if(execute_vm(vm,(size_t)id,&arg,1,&r,1,error,512))fail(error);}else r=native_call(id,n);sink=r;}return now()-t; }
int main(int argc,char**argv) {
 if(argc<5){fail("mode backend dll size");}int sdk=!strcmp(argv[2],"c-sdk");char error[512]={0};AgVM *vm=NULL;double load_ms=0,init_ms=0;
 printf("{");memory("process_base");
 if(sdk){double t=now();HMODULE h=LoadLibraryA(argv[3]);if(!h)fail("LoadLibrary failed");bind(h);load_ms=(now()-t)*1000;t=now();vm=create_vm(generated_functions,FUNCTION_COUNT,AG_RUNTIME_DEFAULT_MEMORY_LIMIT,error,512);if(!vm)fail(error);init_ms=(now()-t)*1000;}
 double first=now();if(vm){int64_t arg=41,r=0;if(execute_vm(vm,ID_identity,&arg,1,&r,1,error,512)||r!=42)fail("warmup failed");}else if(native_identity(41)!=42)fail("warmup failed");double first_ms=(now()-first)*1000;printf(",\"load_ms\":%.9f,\"vm_init_ms\":%.9f,\"first_call_ms\":%.9f,",load_ms,init_ms,first_ms);memory("ready");
 if(!strcmp(argv[1],"memory")){
  size_t count=(size_t)strtoull(argv[4],NULL,10);int64_t ptr=0,*data=NULL;double t=now();if(count){if(sdk){if(alloc_vm(vm,count,&ptr,error,512))fail(error);}else{data=calloc(count,sizeof(*data));if(!data)fail("calloc failed");}}
  double alloc_ms=(now()-t)*1000;printf(",\"alloc_ms\":%.9f,",alloc_ms);memory("allocated");t=now();
  for(size_t i=0;i<count;i+=512){if(sdk){if(write_vm(vm,ptr,i,(int64_t)i+1,error,512))fail(error);}else data[i]=(int64_t)i+1;}
  if(count){int64_t last=0;if(sdk){if(read_vm(vm,ptr,0,&last,error,512)||last!=1)fail("memory check failed");}else if(data[0]!=1)fail("memory check failed");}
  printf(",\"touch_ms\":%.9f,",(now()-t)*1000);memory("touched");t=now();if(count){if(sdk){if(free_vm(vm,ptr,error,512))fail(error);}else free(data);}printf(",\"free_ms\":%.9f,",(now()-t)*1000);memory("freed");
 }else{
  printf(",\"cases\":[");for(int k=0;k<CASE_COUNT;++k){int id=cases[k].id,n=cases[k].n;int64_t arg=n,r=0;if(vm){if(execute_vm(vm,id,&arg,1,&r,1,error,512))fail(error);}else r=native_call(id,n);if(r!=cases[k].expected)fail(cases[k].name);
   size_t calls=1;double elapsed;do{elapsed=batch(vm,id,n,calls,error);if(elapsed>=0.08||calls>=16777216)break;double factor=0.10/(elapsed>1e-8?elapsed:1e-8);if(factor>16)factor=16;if(factor<2)factor=2;calls=(size_t)(calls*factor);}while(1);
   if(k){printf(",");}printf("{\"name\":\"%s\",\"calls\":%llu,\"elapsed_ms\":%.9f,\"ns_per_call\":%.9f,\"result\":%lld}",cases[k].name,(unsigned long long)calls,elapsed*1000,elapsed*1e9/calls,(long long)r);
  }printf("]");
 }
 if(vm){destroy_vm(vm);}printf("}\n");return 0;
}


