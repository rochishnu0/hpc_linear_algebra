#include <iostream>
#include <algorithm>
// implementing bitonic sort without recusrion 
using namespace std;
void bitonicSort(int a[], int n){
    for (int len=2 ; len<=n ; len*=2){
        for (int start=0; start<n; start+=len){
            bool ascending = (start/len)%2==0;
            // segement 0 ascending ,segement 1 descending ,segment 2 ascending and so on 
            for (int distance=len/2; distance>0; distance/=2){
                for (int i = start; i< start+len -distance; i++){
                    if(ascending&& a[i]>a[i+distance] || !ascending && a[i]<a[i+distance]){
                        swap(a[i],a[i+distance]);
                    }
                }
            }
        }
    }
}
int main(){
    int a[]={3,7,4,8,6,2,1,5};
    int n = sizeof(a)/sizeof(a[0]);
    bitonicSort(a,n);
    for (int i=0; i<n; i++){
        cout<<a[i]<<" ";
    }
    cout<<endl;
    return 0;
}