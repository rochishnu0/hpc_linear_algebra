#include <bits/stdc++.h>
#include <iostream>
void compAndSwap(int a[], int i, int j, int up){
    if(up == (a[i]>a[j])){
        int temp = a[i];
        a[i] = a[j];
        a[j] = temp;
    }
}
void bitonicMerge(int a[], int low, int count ,int up){
    if (count >1 ){
        int k =count/2;
        for(int i=low; i< low+ k; i++){
            compAndSwap(a,i,i+k,up);
        }
        bitonicMerge(a,low,k,up);
        bitonicMerge(a,low+k,k,up);
    }
}
// int up =1 for ascending, 0 for descending 
void bitonicSort(int a[], int low, int count, int up){
    if(count>1){
        int k = count/2;
        bitonicSort(a, low,k,1);
        bitonicSort(a, low+k,k,0);
        bitonicMerge(a,low,count,up);
    }
}
void sort(int a[], int N, int up){
    bitonicSort(a, 0, N, up);
}
int main(){
    int a[]={3,7,4,8,6,2,1,5};
    int N = sizeof(a)/sizeof(a[0]);
    int up =1 ;
    sort(a,N,up);
    // display a
    for(int i=0; i<N; i++){
        std::cout<<a[i]<<" ";
    }
    std::cout<<std::endl;
    return 0;
}